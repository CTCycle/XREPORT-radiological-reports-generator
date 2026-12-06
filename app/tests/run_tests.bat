@echo off
setlocal EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..\..") do set "PROJECT_ROOT=%%~fI"
set "APP_DIR=%PROJECT_ROOT%\app"
set "SERVER_DIR=%APP_DIR%\server"
set "CLIENT_DIR=%APP_DIR%\client"
set "TESTS_DIR=%APP_DIR%\tests"
set "RUNTIME_CACHE_DIR=%PROJECT_ROOT%\runtimes\cache"
set "UV_CACHE_DIR=%RUNTIME_CACHE_DIR%\uv"
set "PIP_CACHE_DIR=%RUNTIME_CACHE_DIR%\pip"
set "NPM_CACHE_DIR=%RUNTIME_CACHE_DIR%\npm"
set "PLAYWRIGHT_BROWSERS_PATH=%RUNTIME_CACHE_DIR%\playwright-browsers"
set "XREPORT_CACHE_ROOT=%RUNTIME_CACHE_DIR%"
set "XDG_CACHE_HOME=%RUNTIME_CACHE_DIR%"
set "PYTEST_CACHE_DIR=%RUNTIME_CACHE_DIR%\pytest"
set "PYTEST_BASETEMP=%RUNTIME_CACHE_DIR%\pytest-tmp\full-%RANDOM%"
set "RUFF_CACHE_DIR=%RUNTIME_CACHE_DIR%\ruff"
set "MYPY_CACHE_DIR=%RUNTIME_CACHE_DIR%\mypy"
set "PYTHONPYCACHEPREFIX=%RUNTIME_CACHE_DIR%\python"
set "COVERAGE_FILE=%RUNTIME_CACHE_DIR%\coverage\.coverage"
set "NPM_CONFIG_CACHE=%NPM_CACHE_DIR%"
set "HF_CACHE_DIR="
set "TRANSFORMERS_CACHE="
set "SETTINGS_ENV=%PROJECT_ROOT%\settings\.env"
set "VENV_PYTHON=%SERVER_DIR%\.venv\Scripts\python.exe"
set "STUDIO_VENV_PYTHON=%SERVER_DIR%\.venv-studio\Scripts\python.exe"
set "RUNTIME_NPM=%PROJECT_ROOT%\runtimes\nodejs\npm.cmd"

for %%D in ("%RUNTIME_CACHE_DIR%" "%UV_CACHE_DIR%" "%PIP_CACHE_DIR%" "%NPM_CACHE_DIR%" "%PLAYWRIGHT_BROWSERS_PATH%" "%PYTEST_CACHE_DIR%" "%PYTEST_BASETEMP%" "%RUFF_CACHE_DIR%" "%MYPY_CACHE_DIR%" "%PYTHONPYCACHEPREFIX%" "%RUNTIME_CACHE_DIR%\coverage") do if not exist "%%~D" mkdir "%%~D" >nul 2>&1

set "FASTAPI_HOST=127.0.0.1"
set "FASTAPI_PORT=5003"
set "UI_HOST=127.0.0.1"
set "UI_PORT=8003"
set "STUDIO_FASTAPI_PORT=5013"
set "STUDIO_UI_PORT=8013"
set "TEST_RESULT=0"
set "BACKEND_PHASE=SKIPPED"
set "FRONTEND_BOOTSTRAP_PHASE=SKIPPED"
set "FRONTEND_UNIT_PHASE=SKIPPED"
set "PYTEST_PHASE=SKIPPED"
set "LAUNCHER_CLEANUP_PHASE=SKIPPED"
set "LIVE_SERVER_PHASE=SKIPPED"
set "STARTED_BACKEND=0"
set "STARTED_FRONTEND=0"
set "STARTED_STUDIO_BACKEND=0"
set "STARTED_STUDIO_FRONTEND=0"

if exist "%SETTINGS_ENV%" (
  for /f "usebackq tokens=* delims=" %%L in ("%SETTINGS_ENV%") do (
    set "line=%%L"
    if not "!line!"=="" if "!line:~0,1!" NEQ "#" if "!line:~0,1!" NEQ ";" (
      for /f "tokens=1,* delims==" %%A in ("!line!") do (
        if /i "%%A"=="FASTAPI_HOST" set "FASTAPI_HOST=%%B"
        if /i "%%A"=="FASTAPI_PORT" set "FASTAPI_PORT=%%B"
        if /i "%%A"=="UI_HOST" set "UI_HOST=%%B"
        if /i "%%A"=="UI_PORT" set "UI_PORT=%%B"
        if /i "%%A"=="STUDIO_FASTAPI_PORT" set "STUDIO_FASTAPI_PORT=%%B"
      )
    )
  )
)

set "TEST_FASTAPI_HOST=%FASTAPI_HOST%"
set "TEST_UI_HOST=%UI_HOST%"
if /i "%TEST_FASTAPI_HOST%"=="0.0.0.0" set "TEST_FASTAPI_HOST=127.0.0.1"
if /i "%TEST_FASTAPI_HOST%"=="::" set "TEST_FASTAPI_HOST=127.0.0.1"
if /i "%TEST_FASTAPI_HOST%"=="[::]" set "TEST_FASTAPI_HOST=127.0.0.1"
if /i "%TEST_UI_HOST%"=="0.0.0.0" set "TEST_UI_HOST=127.0.0.1"
if /i "%TEST_UI_HOST%"=="::" set "TEST_UI_HOST=127.0.0.1"
if /i "%TEST_UI_HOST%"=="[::]" set "TEST_UI_HOST=127.0.0.1"

set "APP_TEST_BACKEND_URL=http://%TEST_FASTAPI_HOST%:%FASTAPI_PORT%"
set "APP_TEST_FRONTEND_URL=http://%TEST_UI_HOST%:%UI_PORT%"
set "APP_TEST_STUDIO_BACKEND_URL=http://%TEST_FASTAPI_HOST%:%STUDIO_FASTAPI_PORT%"
set "APP_TEST_STUDIO_FRONTEND_URL=http://%TEST_UI_HOST%:%STUDIO_UI_PORT%"
set "API_BASE_URL=%APP_TEST_BACKEND_URL%"
set "UI_BASE_URL=%APP_TEST_FRONTEND_URL%"

if "%STANDARD_TEST_SKIP_LIVE_SERVERS%"=="" set "STANDARD_TEST_SKIP_LIVE_SERVERS=false"
if "%STANDARD_TEST_SKIP_FRONTEND%"=="" set "STANDARD_TEST_SKIP_FRONTEND=false"
if "%STANDARD_TEST_SKIP_CLIENT_TESTS%"=="" set "STANDARD_TEST_SKIP_CLIENT_TESTS=false"

if exist "%VENV_PYTHON%" (
  set "PYTHON_CMD=%VENV_PYTHON%"
) else (
  echo [ERROR] Missing backend venv: "%VENV_PYTHON%"
  echo [ERROR] Run setup_and_maintenance.ps1 and select Install / update dependencies first.
  exit /b 1
)

if exist "%RUNTIME_NPM%" (
  set "NPM_CMD=%RUNTIME_NPM%"
) else (
  where npm >nul 2>&1
  if errorlevel 1 (
    echo [ERROR] npm runtime not found.
    exit /b 1
  )
  set "NPM_CMD=npm"
)

set "INFERENCE_UVICORN_APP=xreport_inference.app:app"
set "STUDIO_UVICORN_APP=xreport_studio.app:app"
set "BACKEND_WORKDIR=%APP_DIR%"
set "PYTHONPATH=%APP_DIR%"

echo.
echo ============================================================
echo  Standard Test Runner
echo ============================================================
echo [INFO] Project root: %PROJECT_ROOT%
echo [INFO] Backend URL : %APP_TEST_BACKEND_URL%
echo [INFO] Frontend URL: %APP_TEST_FRONTEND_URL%
echo [INFO] Studio backend URL : %APP_TEST_STUDIO_BACKEND_URL%
echo [INFO] Studio frontend URL: %APP_TEST_STUDIO_FRONTEND_URL%
echo.

set "PYTEST_TARGET=%TESTS_DIR%"
if not "%STANDARD_TEST_PYTEST_TARGET%"=="" set "PYTEST_TARGET=%STANDARD_TEST_PYTEST_TARGET%"
set "HAS_E2E=0"
if exist "%TESTS_DIR%\e2e" set "HAS_E2E=1"

if /i "%STANDARD_TEST_SKIP_LIVE_SERVERS%"=="false" if "%HAS_E2E%"=="1" (
  set "LIVE_SERVER_PHASE=PASS"

  curl -s --max-time 2 "%APP_TEST_BACKEND_URL%/docs" >nul 2>&1
  if errorlevel 1 (
    echo [INFO] Starting backend server...
    start "" /B /D "%BACKEND_WORKDIR%" "%PYTHON_CMD%" -m uvicorn %INFERENCE_UVICORN_APP% --host %FASTAPI_HOST% --port %FASTAPI_PORT% --log-level warning >nul 2>&1
    set "STARTED_BACKEND=1"
  )

  curl -s --max-time 2 "%APP_TEST_STUDIO_BACKEND_URL%/docs" >nul 2>&1
  if errorlevel 1 (
    if not exist "%STUDIO_VENV_PYTHON%" (
      echo [ERROR] XREPORT Studio environment is missing: "%STUDIO_VENV_PYTHON%"
      echo [ERROR] Run setup_and_maintenance.ps1 -Action InstallStudio before the full live-server test suite.
      set "LIVE_SERVER_PHASE=FAIL"
      set "TEST_RESULT=1"
      goto cleanup
    )
    echo [INFO] Starting Studio backend server...
    set "XREPORT_APP=studio"
    start "" /B /D "%BACKEND_WORKDIR%" "%STUDIO_VENV_PYTHON%" -m uvicorn %STUDIO_UVICORN_APP% --host %FASTAPI_HOST% --port %STUDIO_FASTAPI_PORT% --log-level warning >nul 2>&1
    set "XREPORT_APP="
    set "STARTED_STUDIO_BACKEND=1"
  )

  if /i "%STANDARD_TEST_SKIP_FRONTEND%"=="false" if exist "%CLIENT_DIR%\package.json" (
    curl -s --max-time 2 "%APP_TEST_FRONTEND_URL%" >nul 2>&1
    if errorlevel 1 (
      if not exist "%CLIENT_DIR%\node_modules" (
        echo [INFO] Installing frontend dependencies...
        if exist "%CLIENT_DIR%\package-lock.json" (
          call "%NPM_CMD%" --prefix "%CLIENT_DIR%" ci
          if errorlevel 1 call "%NPM_CMD%" --prefix "%CLIENT_DIR%" install
        ) else (
          call "%NPM_CMD%" --prefix "%CLIENT_DIR%" install
        )
        if errorlevel 1 (
          set "LIVE_SERVER_PHASE=FAIL"
          set "TEST_RESULT=1"
          goto cleanup
        )
      )

      if not exist "%CLIENT_DIR%\dist" (
        echo [INFO] Building frontend...
        call "%NPM_CMD%" --prefix "%CLIENT_DIR%" run build
        if errorlevel 1 (
          set "LIVE_SERVER_PHASE=FAIL"
          set "TEST_RESULT=1"
          goto cleanup
        )
      )

      echo [INFO] Starting frontend preview server...
      start "" /B /D "%CLIENT_DIR%" "%NPM_CMD%" run preview -- --host %UI_HOST% --port %UI_PORT% >nul 2>&1
      set "STARTED_FRONTEND=1"
    )

    curl -s --max-time 2 "%APP_TEST_STUDIO_FRONTEND_URL%" >nul 2>&1
    if errorlevel 1 (
      if not exist "%CLIENT_DIR%\dist\studio-angular" (
        echo [INFO] Building Studio frontend...
        call "%NPM_CMD%" --prefix "%CLIENT_DIR%" run build:studio
        if errorlevel 1 (
          set "LIVE_SERVER_PHASE=FAIL"
          set "TEST_RESULT=1"
          goto cleanup
        )
      )

      echo [INFO] Starting Studio frontend preview server...
      start "" /B /D "%CLIENT_DIR%" "%NPM_CMD%" run preview -- --host %UI_HOST% --port %STUDIO_UI_PORT% --dist "%CLIENT_DIR%\dist\studio-angular\browser" --backend-port %STUDIO_FASTAPI_PORT% >nul 2>&1
      set "STARTED_STUDIO_FRONTEND=1"
    )
  )

  echo [INFO] Waiting for live services...
  set "ATTEMPTS=0"
  :wait_loop
  if !ATTEMPTS! geq 90 (
    set "LIVE_SERVER_PHASE=FAIL"
    set "TEST_RESULT=1"
    goto cleanup
  )

  curl -s --max-time 2 "%APP_TEST_BACKEND_URL%/docs" >nul 2>&1
  if errorlevel 1 (
    set /a ATTEMPTS+=1
    timeout /t 1 /nobreak >nul 2>&1
    goto wait_loop
  )

  curl -s --max-time 2 "%APP_TEST_STUDIO_BACKEND_URL%/docs" >nul 2>&1
  if errorlevel 1 (
    set /a ATTEMPTS+=1
    timeout /t 1 /nobreak >nul 2>&1
    goto wait_loop
  )

  if "%STARTED_FRONTEND%"=="1" (
    curl -s --max-time 2 "%APP_TEST_FRONTEND_URL%" >nul 2>&1
    if errorlevel 1 (
      set /a ATTEMPTS+=1
      timeout /t 1 /nobreak >nul 2>&1
      goto wait_loop
    )
  )

  if "%STARTED_STUDIO_FRONTEND%"=="1" (
    curl -s --max-time 2 "%APP_TEST_STUDIO_FRONTEND_URL%" >nul 2>&1
    if errorlevel 1 (
      set /a ATTEMPTS+=1
      timeout /t 1 /nobreak >nul 2>&1
      goto wait_loop
    )
  )
)

echo [STEP] Running Python tests...
set "PYTEST_IGNORES="
set "STUDIO_E2E_TARGETS="
if "%PYTEST_TARGET%"=="%TESTS_DIR%" (
  for %%N in (test_training_api.py test_upload_api.py test_dataset_workflow.py test_preparation_filesystem.py test_studio_ui.py) do (
    set "PYTEST_IGNORES=!PYTEST_IGNORES! --ignore="%TESTS_DIR%\e2e\%%N""
    set "STUDIO_E2E_TARGETS=!STUDIO_E2E_TARGETS! "%TESTS_DIR%\e2e\%%N""
  )
)
"%PYTHON_CMD%" -m pytest -c "%SERVER_DIR%\pyproject.toml" "%PYTEST_TARGET%" !PYTEST_IGNORES! -v --tb=short --basetemp "%PYTEST_BASETEMP%" %* -o "cache_dir=%PYTEST_CACHE_DIR%"
set "PYTEST_RC=%ERRORLEVEL%"
if not "!STUDIO_E2E_TARGETS!"=="" (
  echo [STEP] Running Studio end-to-end tests...
  set "XREPORT_APP=studio"
  "%PYTHON_CMD%" -m pytest -c "%SERVER_DIR%\pyproject.toml" !STUDIO_E2E_TARGETS! -v --tb=short --basetemp "%PYTEST_BASETEMP%-studio" %* -o "cache_dir=%PYTEST_CACHE_DIR%"
  if errorlevel 1 set "PYTEST_RC=1"
  set "XREPORT_APP="
)
if "%PYTEST_RC%"=="0" (
  set "PYTEST_PHASE=PASS"
) else (
  set "PYTEST_PHASE=FAIL"
  set "TEST_RESULT=1"
)

echo [STEP] Running PowerShell launcher cleanup fixtures...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%TESTS_DIR%\test_launcher_cleanup.ps1"
if errorlevel 1 (
  set "LAUNCHER_CLEANUP_PHASE=FAIL"
  set "TEST_RESULT=1"
) else (
  set "LAUNCHER_CLEANUP_PHASE=PASS"
)

if /i "%STANDARD_TEST_SKIP_FRONTEND%"=="true" goto summary
if /i "%STANDARD_TEST_SKIP_CLIENT_TESTS%"=="true" goto summary
if not exist "%CLIENT_DIR%\package.json" goto summary

set "HAS_FRONTEND_UNIT=0"
findstr /R /C:"\"test:unit\"[ ]*:" "%CLIENT_DIR%\package.json" >nul 2>&1
if not errorlevel 1 set "HAS_FRONTEND_UNIT=1"
set "FRONTEND_BOOTSTRAP_PHASE=PASS"

if "%HAS_FRONTEND_UNIT%"=="1" (
  echo [STEP] Running frontend unit tests...
  call "%NPM_CMD%" --prefix "%CLIENT_DIR%" run test:unit --if-present
  if errorlevel 1 (
    set "FRONTEND_UNIT_PHASE=FAIL"
    set "TEST_RESULT=1"
  ) else (
    set "FRONTEND_UNIT_PHASE=PASS"
  )
)

:summary
echo.
echo ============================================================
echo  Test Summary
echo ============================================================
echo  Live server phase   : %LIVE_SERVER_PHASE%
echo  Python tests        : %PYTEST_PHASE%
echo  Launcher cleanup   : %LAUNCHER_CLEANUP_PHASE%
echo  Frontend bootstrap  : %FRONTEND_BOOTSTRAP_PHASE%
echo  Frontend unit tests : %FRONTEND_UNIT_PHASE%
echo ============================================================
echo.

:cleanup
if "%STARTED_BACKEND%"=="1" (
  call :stop_test_listener FASTAPI_PORT
)
if "%STARTED_FRONTEND%"=="1" (
  call :stop_test_listener UI_PORT
)
if "%STARTED_STUDIO_BACKEND%"=="1" (
  call :stop_test_listener STUDIO_FASTAPI_PORT
)
if "%STARTED_STUDIO_FRONTEND%"=="1" (
  call :stop_test_listener STUDIO_UI_PORT
)

exit /b %TEST_RESULT%

:stop_test_listener
rem Match the local endpoint in a TCP listening row.
powershell.exe -NoProfile -Command ^
  "$port = 0; $value = [Environment]::GetEnvironmentVariable('%~1');" ^
  "if (-not [int]::TryParse($value, [ref]$port) -or $port -lt 1 -or $port -gt 65535) { exit };" ^
  "$pattern = '^\s*TCP\s+\S+:' + $port + '\s+\S+\s+(?:LISTENING|IN\s+ASCOLTO)\s+([1-9]\d*)\s*$';" ^
  "$owners = foreach ($line in (netstat.exe -ano -p tcp)) { if ($line -match $pattern) { [int]$Matches[1] } };" ^
  "foreach ($owner in ($owners | Sort-Object -Unique)) { taskkill.exe /PID $owner /T /F > $null 2>&1 }"
exit /b
