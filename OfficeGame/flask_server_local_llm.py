import json
from loguru import logger
from flask import Flask, request, jsonify

from ollama_agents.lucy import lucy_answer
from ollama_agents.haoshi import haoshi_answer

app = Flask(__name__)

@app.route("/lucy", methods=["POST"])
@app.route("/lucy/", methods=["POST"])
def lucy():
    request_info = json.loads(request.get_data(as_text=True))
    logger.info("---- Incoming request ----")
    logger.info("Request Info:", request_info)
    data = {'answer': lucy_answer(request_info["input_text"])}
    logger.success(f"{data}")
    return jsonify(ok=True, echo=data), 200


@app.route("/haoshi", methods=["POST"])
@app.route("/haoshi/", methods=["POST"])
def haoshi():
    request_info = json.loads(request.get_data(as_text=True))
    logger.info("---- Incoming request ----")
    logger.info("Request Info:", request_info)
    data = {'answer': haoshi_answer(request_info["input_text"])}
    logger.success(f"{data}")
    return jsonify(ok=True, echo=data), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)