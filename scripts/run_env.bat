@echo off
rem Run a command inside the Isaac Sim 5.1.0 + Isaac Lab environment.
rem Mirrors the env vars that `isaaclab.bat -c` writes into the conda activate.d scripts.
rem
rem The paths below are the ones of this machine, where Isaac Sim lives at D:\isaacsim and the
rem Isaac Lab checkout at D:\Users\13694\IsaacLab. Override ISAAC_SIM_PATH / CONDA_ENV / CONDA_BASE
rem in the environment if the installation is somewhere else.
setlocal

if not defined ISAAC_SIM_PATH set "ISAAC_SIM_PATH=D:\isaacsim"
if not defined CONDA_ENV set "CONDA_ENV=env_isaaclab"
if not defined CONDA_BASE set "CONDA_BASE=D:\Users\13694\miniconda3"

set "ISAAC_PATH=%ISAAC_SIM_PATH%"
set "CARB_APP_PATH=%ISAAC_PATH%\kit"
set "EXP_PATH=%ISAAC_PATH%\apps"
set "RESOURCE_NAME=IsaacSim"
set "PYTHONPATH=%ISAAC_PATH%\site"
set "OMNI_KIT_ACCEPT_EULA=YES"
set "PYTHONUNBUFFERED=1"
set "PYTHONIOENCODING=utf-8"

"%CONDA_BASE%\envs\%CONDA_ENV%\python.exe" %*
set "PYTHON_EXIT_CODE=%ERRORLEVEL%"
endlocal & exit /b %PYTHON_EXIT_CODE%