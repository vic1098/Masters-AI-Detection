# TODO
1: need to do a overhaul of the ui, need to make it easier to set-up
    1.1: possibly just create a simple a .exe file people can click on to run the app
        1.1.1: need to be able to select the camera and video

2: look at other forms of AI
    not yolo, possible other versions
        tensor flow, etc

3: re-train the ai
    3.1: get the data set for the AI - basketball court, might need to look at players feet
    3.2: train the AI
    3.3: test if it works on the original video
    3.4: 

4: test the ai in different scenarios
    4.1: find out how to check accuracy of AI
    4.2: test with new videos
    4.3: test with different cameras
    4.4: test different camera angles

---------------------------------------------------------------------------------------------
Method 1: Using PyInstaller (Recommended)
Install PyInstaller: Open your terminal or command prompt and run:
pip install pyinstaller

Create the Executable: Navigate to the directory containing your Python script (e.g., script.py) and run:
pyinstaller --onefile script.py

--onefile creates a single .exe (on Windows) or binary (on macOS/Linux) file.
--noconsole can be added if you are building a GUI application and want to suppress the terminal window.
--icon=icon.ico allows you to set a custom icon for the executable. 
Locate the Output: The compiled executable will be found in the dist folder created in your project directory.  You can copy this file to any compatible computer to run it. 


Method 2: Using py2exe (Windows Only)
If you prefer not to use PyInstaller, py2exe is an alternative for Windows, though it requires a setup.py configuration file. 

Install py2exe:
pip install py2exe

Create setup.py: Create a file named setup.py in the same directory as your script with the following content:
from distutils.core import setup
import py2exe

setup(console=['your_script.py'])

Use setup(windows=['your_script.py']) if you want a GUI window without a console. 
Build the Executable: Run the setup script in the command line:
python setup.py py2exe

The executable will be generated in the newly created dist folder. 
Important Considerations
Platform Specificity: Executables are not cross-platform.  A .exe created on Windows will only run on Windows. To create a macOS or Linux executable, you must run PyInstaller on those respective operating systems.
Performance: The executable runs at approximately the same speed as the original script; PyInstaller merely bundles the necessary files rather than compiling to native machine code. 
Dependencies: Ensure all libraries are installed in the same environment where you run the packaging command, as PyInstaller will bundle the currently installed packages. 
ddf
 --------------------------------------------------------------------------------------------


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

#### To run the combined shot and score tracker:
```shell
streamlit run MastersApp.py
```
Upload a video or select a webcam, then drag the six green markers onto the listed
court landmarks before starting tracking.
<br>

### To Create a requirements.txt
```shell
pip freeze > requiements.txt
```
