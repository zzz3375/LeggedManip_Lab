@echo off
rem Run a command inside the Isaac Sim 5.1.0 + Isaac Lab environment.
rem Mirrors the env vars that `isaaclab.bat -c` writes into the conda activate.d scripts.
setlocal
set "ISAAC_PATH=C:\Users\13694\isaacsim5.1"
set "CARB_APP_PATH=%ISAAC_PATH%\kit"
set "EXP_PATH=%ISAAC_PATH%\apps"
set "RESOURCE_NAME=IsaacSim"
set "PYTHONPATH=%ISAAC_PATH%\site"
set "OMNI_KIT_ACCEPT_EULA=YES"
set "PYTHONUNBUFFERED=1"
set "PYTHONIOENCODING=utf-8"
"C:\Users\13694\anaconda3\envs\env_isaaclab\python.exe" %*
endlocal