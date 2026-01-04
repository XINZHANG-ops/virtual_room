# How to start

## voice
First of all, follow the: https://github.com/index-tts/index-tts to get the models.

Then follow the usage.txt under the index-tts folder to start the flask server to get real time voice. Also follow instructions to first put of a couple your own voice samples, different person has different domain and voice sample, can refer the bottom of file index-tts\indextts\flask_service.py


## Agent
The agent can be use api, which is recommand if you have access. In this project I use the ollama locally
simply start the OfficeGame\flask_server_local_llm.py, it will host all agents as local service.


## Start the Game
Start GameMaker, use **"import project"** to import the OfficeGameVoice.yyz, and it will create a local project of the office game, choose where to save the project.

In the game, the voice will be get from the index-tts local service, the chat will get from each local agent service.
If service is hosted on different pc, make sure they all connected to the exactly same Wifi.
