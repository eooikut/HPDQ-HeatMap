from flask import Blueprint, render_template, current_app, request, jsonify
import pandas as pd
import os
import threading
import pickle
import numpy as np

qlcl_bp = Blueprint('qlcl_bp', __name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(BASE_DIR, 'qc_configs.pkl')
DATA_FILE = os.path.join(BASE_DIR, 'qc_data.pkl')
RAW_FILE = os.path.join(BASE_DIR, 'qc_raw.pkl')

# --- QUẢN LÝ FILE ---
def save_pickle(data, filepath):
    try:
        with open(filepath, 'wb') as f: pickle.dump(data, f)
    except Exception as e: print(f"Save error {filepath}: {e}")

def load_pickle(filepath):
    try:
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f: return pickle.load(f)
    except: pass
    return None

# --- 1. CẤU HÌNH GỐC ---
SCORES_BASE_LOW =  [0, 0, 1, 2, 3, 4, 5]
SCORES_BASE_HIGH = [0, 1, 2, 3, 4, 5, 5]

DEFAULT_CONFIGS = {
    'MI': {
        'target_defect': 'MI',
        # 6 mốc: 100, 200, 300, 400, 500, 600
        'bins': [0, 100, 200, 300, 400, 500, 600, float('inf')],
        'labels': ['0-100', '100-200', '200-300', '300-400', '400-500', '500-600', '>600'],
        'threshold': 5,
        'scores_low': SCORES_BASE_LOW, 'scores_high': SCORES_BASE_HIGH,
        'heatmap_cols': [(0,0,'0'), (1,5,'1-5'), (6,10,'6-10'), (11,20,'11-20'), (21,30,'21-30'), (31,float('inf'),'>30')]
    },
    'PRScale': {
        'target_defect': 'PRScale',
        # 6 mốc: 100 -> 600
        'bins': [0, 100, 200, 300, 400, 500, 600, float('inf')],
        'labels': ['0-100', '100-200', '200-300', '300-400', '400-500', '500-600', '>600'],
        'threshold': 10,
        'scores_low': SCORES_BASE_LOW, 'scores_high': SCORES_BASE_HIGH,
        'heatmap_cols': [(0,0,'0'), (1,10,'1-10'), (11,20,'11-20'), (21,30,'21-30'), (31,40,'31-40'), (41,float('inf'),'>40')]
    },
    'HOLE': {
        'target_defect': 'HOLE',
        # 6 mốc: 1, 200, 400, 600, 800, 1000
        'bins': [0, 1, 200, 400, 600, 800, 1000, float('inf')],
        'labels': ['0', '1-200', '201-400', '401-600', '601-800', '801-1000', '>1000'],
        'threshold': 0,
        'scores_low': SCORES_BASE_LOW, 'scores_high': SCORES_BASE_HIGH,
        'heatmap_cols': [(0,0,'0'), (1,1,'1'), (2,2,'2'), (3,3,'3'), (4,4,'4'), (5,5,'5'), (6,float('inf'),'>5')]
    },
    'RIP': {
        'target_defect': 'RIP',
        # Tương tự HOLE, dùng 6 mốc dừng ở 1000 là hợp lý cho C5
        'bins': [0, 1, 200, 400, 600, 800, 1000, float('inf')],
        'labels': ['0', '1-200', '201-400', '401-600', '601-800', '801-1000', '>1000'],
        'threshold': 0,
        'scores_low': SCORES_BASE_LOW, 'scores_high': SCORES_BASE_HIGH,
        'heatmap_cols': [(0,0,'0'), (1,1,'1'), (2,2,'2'), (3,3,'3'), (4,4,'4'), (5,5,'5'), (6,float('inf'),'>5')]
    }
}

# --- 2. INIT STORE ---
def init_store():
    custom_configs = load_pickle(CONFIG_FILE) or {}
    data = load_pickle(DATA_FILE) or {'tabs': {}, 'time_range': '', 'has_data': False}
    
    valid_names = list(DEFAULT_CONFIGS.keys()) + list(custom_configs.keys())
    if 'tabs' in data:
        data['tabs'] = {k: v for k, v in data['tabs'].items() if k in valid_names}
    
    data['custom_configs'] = custom_configs
    return data

GLOBAL_STORE = init_store()
upload_lock = threading.Lock()

def get_active_configs():
    c = DEFAULT_CONFIGS.copy()
    if 'custom_configs' in GLOBAL_STORE: c.update(GLOBAL_STORE['custom_configs'])
    return c

def calculate_metrics(df):
    tabs_data = {}
    # Lấy tập hợp tất cả các cuộn (bao gồm cả cuộn sạch và cuộn lỗi)
    all_customers = set(df['CustomerID'].unique())
    active_configs = get_active_configs()

    for config_name, config in active_configs.items():
        try:
            target_defect_name = config.get('target_defect', config_name)
            
            # Lấy dữ liệu các cuộn CÓ lỗi này
            df_defect = df[df['DefectClass'] == target_defect_name].copy()
            
            results = [] # Danh sách chứa kết quả cuối cùng (Cho cả bảng và heatmap)
            
            # --- 1. XỬ LÝ CÁC CUỘN CÓ LỖI ---
            if not df_defect.empty:
                df_defect['Size'] = df_defect['Size'].fillna(0)
                df_defect['SizeLabel'] = pd.cut(
                    df_defect['Size'], 
                    bins=config['bins'], 
                    labels=config['labels'], 
                    right=True, 
                    include_lowest=True
                )

                matrix = pd.crosstab(df_defect['CustomerID'], df_defect['SizeLabel'])
                matrix['Total'] = matrix.sum(axis=1)
                
                # Logic tính điểm (C1-C5)
                final_scores = pd.Series(0, index=matrix.index)
                mask_high = matrix['Total'] > config['threshold']
                
                for idx, label in enumerate(config['labels']):
                    if label in matrix.columns:
                        s_low = config['scores_low'][idx] if idx < len(config['scores_low']) else 0
                        s_high = config['scores_high'][idx] if idx < len(config['scores_high']) else 0
                        has_defect = matrix[label] > 0
                        
                        current_score = np.where(mask_high, s_high, s_low)
                        update_mask = has_defect & (current_score >= final_scores)
                        if update_mask.any():
                            final_scores.loc[update_mask] = current_score[update_mask]

                # Đóng gói kết quả cuộn lỗi
                matrix_dict = matrix.to_dict('index')
                for cid, row_data in matrix_dict.items():
                    total = int(row_data.pop('Total'))
                    details = {k: v for k, v in row_data.items() if v > 0}
                    
                    critical_label = config['labels'][0]
                    if details:
                        valid_labels = [k for k in details.keys()]
                        # Tìm label size lớn nhất có lỗi
                        critical_label = max(valid_labels, key=lambda x: config['labels'].index(x) if x in config['labels'] else -1)

                    results.append({
                        'Cuộn': cid, 
                        'Loại': f"C{final_scores[cid]}", # C1 -> C5
                        'Total': total, 
                        'DetailCounts': details,
                        'CriticalLabel': critical_label
                    })

            # --- 2. XỬ LÝ CÁC CUỘN KHÔNG LỖI (C0) ---
            processed_coils = set(item['Cuộn'] for item in results)
            c0_coils = list(all_customers - processed_coils)
            
            # Label thấp nhất (thường là '0' hoặc '0-100')
            lowest_label = config['labels'][0]
            
            # Tạo dữ liệu giả lập cho C0 để thêm vào bảng
            for cid in c0_coils:
                results.append({
                    'Cuộn': cid,
                    'Loại': 'C0',
                    'Total': 0,
                    'DetailCounts': {}, # Không có chi tiết lỗi
                    'CriticalLabel': lowest_label # Mặc định xếp vào nhóm size nhỏ nhất
                })

            count_total = len(all_customers)
            tabs_data[config_name] = build_final_response(results, config, count_total)

        except Exception as e:
            print(f"Error processing {config_name}: {e}")
            continue

    return tabs_data

def build_final_response(defect_list, config, total_rolls):
    defect_list.sort(key=lambda x: (x['Loại'], x['Total']), reverse=True)
    
    # 1. Summary Table
    # Vì defect_list giờ đã chứa cả C0, ta chỉ cần value_counts bình thường
    df_defect = pd.DataFrame(defect_list)
    summary_data = []
    
    if not df_defect.empty:
        summ_df = df_defect['Loại'].value_counts().reset_index()
        summ_df.columns = ['Loại', 'Số Cuộn']
        summary_data = summ_df.to_dict('records')
    
    for item in summary_data:
        item['Tỉ lệ'] = round(item['Số Cuộn'] / total_rolls * 100, 2) if total_rolls > 0 else 0
    
    summary_data.sort(key=lambda x: x['Loại'])
    
    # 2. Heatmap Construction
    matrix_data = []
    col_ranges = config['heatmap_cols'] 
    col_headers = [r[2] for r in col_ranges]

    # Duyệt các dòng (Size)
    for sz in reversed(config['labels']):
        row_obj = {'SizeName': sz, 'Cells': []}
        
        subset = df_defect[df_defect['CriticalLabel'] == sz] if not df_defect.empty else pd.DataFrame()
        
        for start, end, _ in col_ranges:
            coils_in_cell = []
            cnt = 0
            
            if not subset.empty:
                in_range = subset[(subset['Total'] >= start) & (subset['Total'] <= end)]
                cnt = len(in_range)
                if cnt > 0:
                    full_list = in_range['Cuộn'].astype(str).tolist()
                    if len(full_list) > 50:
                        coils_in_cell = full_list[:50] + [f"...và {len(full_list)-50} cuộn khác"]
                    else:
                        coils_in_cell = full_list

            is_high = start > config['threshold']
            score_tbl = config['scores_high'] if is_high else config['scores_low']
            
            c_val = 0
            if sz in config['labels']:
                idx = config['labels'].index(sz)
                if idx < len(score_tbl): c_val = score_tbl[idx]
            
            
            row_obj['Cells'].append({
                'Count': cnt, 
                'Percent': round(cnt/total_rolls*100, 1) if total_rolls > 0 else 0,
                'Class': f"C{c_val}", 
                'CoilList': ",".join(coils_in_cell)
            })
            
        matrix_data.append(row_obj)

    return {
        'summary': summary_data, 
        'details': defect_list, # Danh sách này giờ đã có C0 -> Bảng sẽ hiện
        'matrix': matrix_data, 
        'col_headers': col_headers, 
        'total': total_rolls
    }
# --- ROUTES ---

@qlcl_bp.route('/qlcl', methods=['GET', 'POST'])
def qlcl_page():
    global GLOBAL_STORE
    msg = None
    if not GLOBAL_STORE.get('has_data'): 
        loaded = load_pickle(DATA_FILE)
        if loaded: GLOBAL_STORE = loaded

    if request.method == 'POST':
        with upload_lock:
            file = request.files.get('file')
            if file:
                try:
                    # 1. Chỉ đọc File Excel -> DataFrame
                    target = ['CustomerID', 'Size', 'DefectClass', 'Started']
                    # Thêm engine='calamine' nếu đã cài thư viện để nhanh hơn
                    df = pd.read_excel(file, sheet_name=0, usecols=lambda x: x in target,engine='calamine')
                    if 'CustomerID' in df.columns:
                        # B1: Xóa các dòng không có COIL ID (nếu cần thiết)
                        df = df.dropna(subset=['CustomerID'])
                        
                        # B2: Chuyển sang dạng chữ (String)
                        df['CustomerID'] = df['CustomerID'].astype(str)
                        
                        # B3: Dùng Regex để tìm đuôi ".0" ở cuối và xóa đi
                        df['CustomerID'] = df['CustomerID'].str.replace(r'\.0$', '', regex=True)
                        
                        # B4: Xóa khoảng trắng thừa (nếu có)
                        df['CustomerID'] = df['CustomerID'].str.strip()
                    save_pickle(df, RAW_FILE)
                    
                    t_str = "---"
                    if 'Started' in df.columns:
                        try:
                            df['Started'] = pd.to_datetime(df['Started'], errors='coerce')
                            mn, mx = df['Started'].min(), df['Started'].max()
                            if pd.notnull(mn): t_str = f"{mn.strftime('%d/%m/%Y %H:%M')} - {mx.strftime('%d/%m/%Y %H:%M')}"
                        except: pass
                    
                    tabs_res = calculate_metrics(df)
                    
                    GLOBAL_STORE.update({'tabs': tabs_res, 'time_range': t_str, 'has_data': True})
                    save_pickle(GLOBAL_STORE, DATA_FILE) 
                    msg = "Cập nhật thành công!"
                except Exception as e: msg = f"Lỗi: {e}"
    
    return render_template('qlcl.html', data=GLOBAL_STORE, msg=msg)

@qlcl_bp.route('/add_config', methods=['POST'])
def add_config():
    try:
        data = request.json
        name = data.get('name')
        defect_type = data.get('defect')
        sizes = data.get('sizes')
        groups = data.get('groups') 

        # SỬA: Kiểm tra độ dài là 6 (Thay vì 7 hay 9)
        if not name or not defect_type or len(sizes) != 6 or not groups:
            return jsonify({'status': 'error', 'msg': 'Dữ liệu thiếu. Vui lòng nhập đúng 6 mốc Size.'})

        size_values = []
        try:
            size_values = [float(x) for x in sizes]
        except:
            return jsonify({'status': 'error', 'msg': 'Mốc Size phải là số.'})
            
        if any(x <= 0 for x in size_values):
             return jsonify({'status': 'error', 'msg': 'Mốc Size phải lớn hơn 0.'})
        
        if sorted(size_values) != size_values:
            return jsonify({'status': 'error', 'msg': 'Các mốc Size phải tăng dần.'})

        # Logic tạo Bins và Labels cho 6 số
        bins = [0] + size_values + [float('inf')]
        
        labels = []
        first_val = int(size_values[0])
        if first_val == 1: labels.append("0")
        else: labels.append(f"0-{first_val}")
            
        for i in range(len(size_values)-1):
            labels.append(f"{int(size_values[i])}-{int(size_values[i+1])}")
        labels.append(f">{int(size_values[-1])}")
        threshold = int(groups[0])
        heatmap_cols = [(0, 0, '0')]
        start = 1
        for end in groups:
            end = int(end)
            lbl = str(start) if start == end else f"{start}-{end}"
            heatmap_cols.append((start, end, lbl))
            start = end + 1
        heatmap_cols.append((start, float('inf'), f">{groups[-1]}"))

        new_config = {
            'target_defect': defect_type,
            'bins': bins,
            'labels': labels,
            'threshold': threshold,
            'scores_low': SCORES_BASE_LOW, 
            'scores_high': SCORES_BASE_HIGH,
            'heatmap_cols': heatmap_cols
        }

        GLOBAL_STORE['custom_configs'][name] = new_config
        save_pickle(GLOBAL_STORE['custom_configs'], CONFIG_FILE)
        
        raw_df = load_pickle(RAW_FILE)
        if raw_df is not None:
            GLOBAL_STORE['tabs'] = calculate_metrics(raw_df)
            save_pickle({'tabs': GLOBAL_STORE['tabs'], 'time_range': GLOBAL_STORE['time_range'], 'has_data': True}, DATA_FILE)
            msg = "Thêm thành công!"
        else:
            msg = "Đã lưu cấu hình."

        return jsonify({'status': 'success', 'msg': msg})

    except Exception as e:
        return jsonify({'status': 'error', 'msg': f"Lỗi hệ thống: {str(e)}"})

@qlcl_bp.route('/delete_config', methods=['POST'])
def delete_config():
    try:
        name = request.json.get('name')
        
        # Kiểm tra tồn tại
        if 'custom_configs' in GLOBAL_STORE and name in GLOBAL_STORE['custom_configs']:
            
            # 1. Xóa khỏi RAM (Config & Tabs Data) - Thao tác này cực nhanh
            del GLOBAL_STORE['custom_configs'][name]
            
            if 'tabs' in GLOBAL_STORE and name in GLOBAL_STORE['tabs']:
                del GLOBAL_STORE['tabs'][name]
            save_pickle(GLOBAL_STORE['custom_configs'], CONFIG_FILE)
            return jsonify({'status': 'success', 'msg': f'Đã xóa "{name}".'})
        return jsonify({'status': 'error', 'msg': 'Không thể xóa.'})

    except Exception as e: 
        return jsonify({'status': 'error', 'msg': str(e)})
@qlcl_bp.route('/reset_configs', methods=['POST'])
def reset_configs():
    try:
        # 1. Xóa sạch Custom Configs trên RAM
        GLOBAL_STORE['custom_configs'] = {}
        
        # 2. Xóa các Tab tương ứng trên RAM (Chỉ giữ lại Tab mặc định)
        default_keys = list(DEFAULT_CONFIGS.keys())
        if 'tabs' in GLOBAL_STORE:
            # Chỉ giữ lại các tab có tên trong Default Configs
            GLOBAL_STORE['tabs'] = {k: v for k, v in GLOBAL_STORE['tabs'].items() if k in default_keys}
            
        # 3. Lưu file Config rỗng (Nhanh)
        save_pickle({}, CONFIG_FILE)
        
        # 4. (Tùy chọn) Lưu file Data mới (đã lọc bỏ tab thừa)
        # Vì delete hết nên file data giờ nhẹ hơn, có thể lưu được nếu muốn chắc chắn.
        # save_pickle({'tabs': GLOBAL_STORE['tabs'], ...}, DATA_FILE) 
        
        return jsonify({'status': 'success', 'msg': 'Đã đặt lại mặc định.'})
    except Exception as e:
        return jsonify({'status': 'error', 'msg': str(e)})