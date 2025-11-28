from flask import Flask, redirect, url_for
from routes.qlcl import qlcl_bp


app = Flask(__name__)
app.register_blueprint(qlcl_bp)
@app.route('/')
def index():
    return redirect(url_for('qlcl_bp.qlcl_page'))

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5001,debug=True)