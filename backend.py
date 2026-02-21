import os
from loguru import logger
from main import ChitChatAnalysis
from pathlib import Path
import time
import yaml
from flask import jsonify
from flask import Flask, request

app = Flask(__name__)

CONFIG_PATH = Path(__file__).parent / 'configs' / 'backend_configs.yaml'

with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    config_data = yaml.load(f, Loader=yaml.FullLoader)
# Storage
STORAGE_CONFIGS = config_data.get("Storage", {})
storage_base = Path(STORAGE_CONFIGS.get('base_path'))
os.makedirs(storage_base, exist_ok=True)
app.config['MAIN_INSTANCE'] = ChitChatAnalysis()

# Backend:
BACKEND_CONFIGS = config_data.get("Backend", {})
port = BACKEND_CONFIGS.get('port')


@app.route('/', methods=['GET'])
def hello_world():
    return 'HELLO'


@app.route('/get_asr_result', methods=['POST'])
def get_asr_result():
    # 检查请求中是否包含文件
    if 'file' not in request.files:
        return "No file part in the request", 400

    # 获取batch_id参数的值
    batch_id = request.form.get('batch_id', str(int(time.time() * 1000)))
    file = request.files['file']
    batch_path = storage_base / batch_id
    logger.debug(f"Received args: batch_id={batch_id}")
    # 检查文件名和文件类型
    if file.filename == '':
        return "No file selected", 400
    if file and file.filename.endswith('.wav'):
        # 这里可以对上传的.wav文件进行分析或处理
        # 例如，您可以将其保存到服务器上的某个位置
        file_path = batch_path / 'uploaded_file.wav'
        os.makedirs(file_path.parent, exist_ok=True)
        file.save(file_path)
        if not file_path.exists():
            return '.WAV file upload fail.', 400

    res = app.config['MAIN_INSTANCE'].get_asr_result(str(file_path))
    res_json = {'batch_id': batch_id,
                'transcript': res}
    logger.success(res_json)
    return jsonify(res_json)


@app.route('/analyze_chitchat', methods=['POST'])
def analyze_chitchat():
    # 获取batch_id参数的值
    batch_id = request.form.get('batch_id', str(int(time.time() * 1000)))
    transcript = request.form.get('transcript')
    logger.info(f"Received args: batch_id={batch_id}, transcript:{transcript}")

    res_json = app.config['MAIN_INSTANCE'].get_analysis(transcript, batch_id)
    res_json['batch_id'] = batch_id
    logger.success(res_json)
    return jsonify(res_json)


@app.route('/multiple_run_chat', methods=['POST'])
def multiple_run_chat():
    batch_id = request.form.get('batch_id', str(int(time.time() * 1000)))
    question = request.form.get('question')
    transcript = request.form.get('transcript')

    logger.info(f"Received args: batch_id={batch_id}, question={question}, transcript={transcript}")
    answer = app.config['MAIN_INSTANCE'].multiple_run_chat(question, batch_id, transcript=transcript)
    response_data = {
        'batch_id': batch_id,
        'answer': answer
    }
    logger.success(response_data)
    return jsonify(response_data)


if __name__ == '__main__':
    app.run("0.0.0.0", port=port)
