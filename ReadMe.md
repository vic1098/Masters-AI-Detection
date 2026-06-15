# Welcome to my 4th year final project - Real Time Statistical Analysis with AI in Sport 

You need to have a version of python installed locally before continuing - you can install this from the python website <br>
For this project I used Python 3.12 <br>
NOTE: You need to create a folder within the project called "local" so the project can save the detection video <br>

## To get the project started you need to create a virtual environment - this is not necessary, it just keeps all packages local to the project rather than global to all projects, hence minimising package descrepencies across projects
ctrl shift p <br>
python: Create Environment <br>
venv <br>
select desired python environment <br>
<br>

## Once finished install packages from the requirements.txt or just pip install from the requirements.txt 
### In the terminal run the following Commands:<br>

#### To work in the .venv
```shell
.venv/Scripts/activate
```
<br>

#### To install from requirements.txt with no venv
```shell
py -m pip install -r requirements.txt
```
<br>

#### To install from requirements.txt with venv
```shell
pip install -r requirements.txt
```
<br>

#### To install a specific package - with no venv
```shell
py -m pip install <package-name>
```
<br>

#### To install a specific package - with venv
```shell
pip install <package-name>
```
<br>

#### To run the streamlit project - with no venv:
```shell
py -m streamlit run app.py
```
<br>

#### To run the streamlit project - with venv:
```shell
streamlit run app.py
```
<br>

### To Create a requirements.txt
```shell
pip freeze > requiements.txt
```
