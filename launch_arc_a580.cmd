@echo off
setlocal EnableExtensions DisableDelayedExpansion

:: ============================================================================
:: VIctory / KLBF Lab - Intel Arc Universal (A380 / A580 / A750 / A770 / B570 / B580 / iGPU)
:: ============================================================================
::   Usage:
::     launch_arc_a580.cmd
::     launch_arc_a580.cmd --no-intro
::     launch_arc_a580.cmd --prebuild-fast
::     launch_arc_a580.cmd ".\title\title.exe"
::
::   Set VICTORY_GAME_EXE or VICTORY_GAME_DIR, or pass the title as an argument.
:: ============================================================================

for %%I in ("%~dp0.") do set "ROOT=%%~fI"
cd /d "%ROOT%"

:: --- Mode & Paths ---
set "PREBUILD_MODE=0"
set "PREBUILD_EARLY_ONLY=0"
set "PREBUILD_STAGE2=wait"
:parse_args
if /i "%~1"=="--no-intro" (
    set "VICTORY_SKIP_INTRO=3"
    shift
    goto :parse_args
)
if /i "%~1"=="--prebuild" (
    set "PREBUILD_MODE=1"
    set "PREBUILD_EARLY_ONLY=1"
    set "PREBUILD_STAGE2=wait"
    shift
    goto :parse_args
)
if /i "%~1"=="--prebuild-fast" (
    set "PREBUILD_MODE=1"
    set "PREBUILD_EARLY_ONLY=1"
    set "PREBUILD_STAGE2=stage1"
    shift
    goto :parse_args
)
if /i "%~1"=="--prebuild-all" (
    set "PREBUILD_MODE=1"
    set "PREBUILD_EARLY_ONLY=0"
    set "PREBUILD_STAGE2=wait"
    shift
    goto :parse_args
)

if not "%~1"=="" set "GAME_EXE=%~1"
if not defined GAME_EXE if defined VICTORY_GAME_EXE set "GAME_EXE=%VICTORY_GAME_EXE%"
if not defined GAME_EXE if defined VICTORY_GAME_DIR if exist "%VICTORY_GAME_DIR%\game_scarlett_master.exe" set "GAME_EXE=%VICTORY_GAME_DIR%\game_scarlett_master.exe"
if not defined GAME_EXE if defined VICTORY_GAME_DIR (
    for %%E in ("%VICTORY_GAME_DIR%\*.exe") do if not defined GAME_EXE set "GAME_EXE=%%~fE"
)

if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"

if not defined VICTORY_EXE (
    if exist "%ROOT%\target\release\victory.exe" (
        set "VICTORY_EXE=%ROOT%\target\release\victory.exe"
    ) else if exist "%ROOT%\target\diag\victory.exe" (
        set "VICTORY_EXE=%ROOT%\target\diag\victory.exe"
    ) else if exist "%ROOT%\victory.exe" (
        set "VICTORY_EXE=%ROOT%\victory.exe"
    )
)

:: --- Bundled DLL Directories (Agility SDK, DXC 1.8/1.9, Intel XeSS 2 SDK) ---
if not defined VICTORY_D3D12_SDK_PATH set "VICTORY_D3D12_SDK_PATH=%ROOT%\D3D12"
if not defined VICTORY_DXC_DIR        set "VICTORY_DXC_DIR=%ROOT%"
if not defined VICTORY_XESS_DIR       set "VICTORY_XESS_DIR=%ROOT%\xess"

:: --- Phase 4: igdext64.dll (Get Cached Blob + Throttle Policy + Anti-TDR) ---
if not defined VICTORY_INTEL_CACHED_BLOB     set "VICTORY_INTEL_CACHED_BLOB=auto"
if not defined VICTORY_INTEL_BLOB_STAGE2     set "VICTORY_INTEL_BLOB_STAGE2=wait"
if not defined VICTORY_D3D12_BACKGROUND      set "VICTORY_D3D12_BACKGROUND=0"
if not defined VICTORY_INTEL_THROTTLE        set "VICTORY_INTEL_THROTTLE=0"
if not defined VICTORY_WORLD_SINGLE_SUBMIT    set "VICTORY_WORLD_SINGLE_SUBMIT=auto"
if not defined VICTORY_WORLD_WARM_COOLDOWN_MS set "VICTORY_WORLD_WARM_COOLDOWN_MS=1500"
if not defined VICTORY_WORLD_ENTRY_FRAMES     set "VICTORY_WORLD_ENTRY_FRAMES=5"

:: --- Phase 4: Crash / TDR Exact-Point Diagnostics (DRED + Intel Breadcrumbs) ---
if not defined VICTORY_D3D12_DRED            set "VICTORY_D3D12_DRED=0"
if not defined VICTORY_DRED_MARKERS          set "VICTORY_DRED_MARKERS=0"
if not defined VICTORY_INTEL_BREADCRUMBS     set "VICTORY_INTEL_BREADCRUMBS=0"

:: --- Phase 4 (--features xess): Intel XeSS-SR (XMX) + XeLL + optional 1:1 FG ---
if not defined VICTORY_XESS                  set "VICTORY_XESS=1"
if not defined VICTORY_XESS_QUALITY          set "VICTORY_XESS_QUALITY=auto"
if not defined VICTORY_XESS_SANITIZE         set "VICTORY_XESS_SANITIZE=1"
if not defined VICTORY_XELL                  set "VICTORY_XELL=1"
if not defined VICTORY_XESS_FG               set "VICTORY_XESS_FG=0"
if not defined VICTORY_GPU_PROF              set "VICTORY_GPU_PROF=auto"

:: --- Phases 1-3 + PR 2: Intel Arc Dynamic Hardware & VRAM Auto-Scaling ---
if not defined VICTORY_TURBO_THREADS         set "VICTORY_TURBO_THREADS=auto"
if not defined VICTORY_VIEW_LIMIT            set "VICTORY_VIEW_LIMIT=1000000"
if not defined VICTORY_EMPTY_CONSTANTS       set "VICTORY_EMPTY_CONSTANTS=null"
if not defined VICTORY_WAVE_SIZE_MODE        set "VICTORY_WAVE_SIZE_MODE=auto"
if not defined VICTORY_WAVE_WIDE             set "VICTORY_WAVE_WIDE=5dc3b25986622949,6f225b641c5b0708,369cbe906ea72764,2cc4c197ee29e291,1f1fbd86759b3da2"
if not defined VICTORY_SKIP_TILED_SHADOWS    set "VICTORY_SKIP_TILED_SHADOWS=0"
if not defined VICTORY_TEXTURE_BACK          set "VICTORY_TEXTURE_BACK=1"
if not defined VICTORY_GROUP_SYNC            set "VICTORY_GROUP_SYNC=2"
if not defined VICTORY_HELPER_OWN            set "VICTORY_HELPER_OWN=1"
if not defined VICTORY_STRIDE_CBV            set "VICTORY_STRIDE_CBV=1"
if not defined VICTORY_SHADER_OPT            set "VICTORY_SHADER_OPT=63"
if not defined VICTORY_INDIRECT_COMPACT      set "VICTORY_INDIRECT_COMPACT=1"
if not defined VICTORY_INDIRECT_BATCH        set "VICTORY_INDIRECT_BATCH=2"
if not defined VICTORY_TEXTURE_DROP_MIPS     set "VICTORY_TEXTURE_DROP_MIPS=auto"
if not defined VICTORY_TEXTURE_MAX_DIM       set "VICTORY_TEXTURE_MAX_DIM=auto"
if not defined VICTORY_DEPTH_DROP_STENCIL    set "VICTORY_DEPTH_DROP_STENCIL=auto"
if not defined VICTORY_ULC_OPT               set "VICTORY_ULC_OPT=1"
if not defined VICTORY_RENDER_PASS           set "VICTORY_RENDER_PASS=0"
:: --- Dynamic VRAM & Streaming (auto-scales across 6 GB / 8 GB / 12 GB / 16 GB+ & Arc iGPU) ---
:: set "VICTORY_VRAM_CEILING_MB=5632"
if not defined VICTORY_CARD_BUFFERS_MB        set "VICTORY_CARD_BUFFERS_MB=auto"
if not defined VICTORY_CARD_BUFFERS_MIN_KB    set "VICTORY_CARD_BUFFERS_MIN_KB=64"
if not defined VICTORY_CARD_WINDOWS_MB        set "VICTORY_CARD_WINDOWS_MB=auto"
if not defined VICTORY_CARD_REHASH_RUNS       set "VICTORY_CARD_REHASH_RUNS=1"
if not defined VICTORY_LEVELS_ON_DEMAND       set "VICTORY_LEVELS_ON_DEMAND=1"
if not defined VICTORY_LEVELS_MIN_KB          set "VICTORY_LEVELS_MIN_KB=256"
if not defined VICTORY_TEXTURE_BUDGET_MB      set "VICTORY_TEXTURE_BUDGET_MB=auto"
if not defined VICTORY_TEXTURE_STAGE_MS       set "VICTORY_TEXTURE_STAGE_MS=16"
if not defined VICTORY_RESIDENCY_HIGH         set "VICTORY_RESIDENCY_HIGH=1"
if not defined VICTORY_STAGING_BLOCK_MB       set "VICTORY_STAGING_BLOCK_MB=auto"
if not defined VICTORY_POOL_GATE              set "VICTORY_POOL_GATE=1"
if not defined VICTORY_STAGING_KEPT           set "VICTORY_STAGING_KEPT=auto"
if not defined VICTORY_SHADOW_IDLE_POOL_MB    set "VICTORY_SHADOW_IDLE_POOL_MB=auto"
if not defined VICTORY_MAX_PRELUDES           set "VICTORY_MAX_PRELUDES=auto"
if not defined VICTORY_DSTORAGE_STAGING_MB    set "VICTORY_DSTORAGE_STAGING_MB=auto"
if not defined VICTORY_LATE_WAIT              set "VICTORY_LATE_WAIT=3"
if not defined VICTORY_LATE_RECYCLE           set "VICTORY_LATE_RECYCLE=2"
if not defined VICTORY_LATE_WAIT_LISTS        set "VICTORY_LATE_WAIT_LISTS=384"
if not defined VICTORY_WATCH_VIEW_SKIP        set "VICTORY_WATCH_VIEW_SKIP=1"
if not defined VICTORY_SKIP_INTRO             set "VICTORY_SKIP_INTRO=3"
if not defined VICTORY_WIDE_BACK              set "VICTORY_WIDE_BACK=1"
if not defined VICTORY_WIDE_REFRESH           set "VICTORY_WIDE_REFRESH=1"
if not defined VICTORY_JOIN_COPIES            set "VICTORY_JOIN_COPIES=1"
if not defined VICTORY_HEAP_FULL_EVERY        set "VICTORY_HEAP_FULL_EVERY=256"
if not defined VICTORY_RELAY_COPY_QUEUE       set "VICTORY_RELAY_COPY_QUEUE=0"
if not defined VICTORY_PIPELINE_WAIT_MS       set "VICTORY_PIPELINE_WAIT_MS=0"
if not defined VICTORY_LIBRARY_STORE_LATER    set "VICTORY_LIBRARY_STORE_LATER=1"
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=info"
if not defined VICTORY_CPU_VISIBLE_VRAM_MB    set "VICTORY_CPU_VISIBLE_VRAM_MB=0"
if not defined KLBF_8GB_SAFE                  set "KLBF_8GB_SAFE=0"
if not defined VICTORY_TEXTURE_MIP_DROP       set "VICTORY_TEXTURE_MIP_DROP=auto"
if not defined VICTORY_TEXTURE_FORCE_MIP_DROP set "VICTORY_TEXTURE_FORCE_MIP_DROP=auto"
if not defined VICTORY_TEXTURE_ADAPTIVE_MIP   set "VICTORY_TEXTURE_ADAPTIVE_MIP=1"
if not defined VICTORY_FAST_COPY              set "VICTORY_FAST_COPY=1"
:: KLBF_EMERGENCY_RECLAIM оставить ВЫКЛЮЧЕННЫМ (вызывает трэшинг/флики текстур)
:: set "KLBF_EMERGENCY_RECLAIM=1"
set "VICTORY_DSTORAGE_IO=handles"
set "VICTORY_DSTORAGE_SORT=1"
if not defined VICTORY_DSTORAGE_PRIORITY set "VICTORY_DSTORAGE_PRIORITY=-1"
:: --- PR 3: CPU Hot-Path, Readback Cut & Reaper ---
if not defined VICTORY_WC_NO_BACK            set "VICTORY_WC_NO_BACK=1"
if not defined VICTORY_WC_STATS              set "VICTORY_WC_STATS=1"
if not defined VICTORY_REAPER                set "VICTORY_REAPER=1"
if not defined KLBF_LIST_LAZY                set "KLBF_LIST_LAZY=1"
if not defined KLBF_REFRESH_COALESCE         set "KLBF_REFRESH_COALESCE=1"
if not defined KLBF_SHRINK_KEPT              set "KLBF_SHRINK_KEPT=1"
if not defined KLBF_PRIORITY                 set "KLBF_PRIORITY=1"
if not defined VICTORY_AMBIENT               set "VICTORY_AMBIENT=0.85"
if not defined VICTORY_AMBIENT_AIR           set "VICTORY_AMBIENT_AIR=1.0"
if not defined VICTORY_AMBIENT_MOST          set "VICTORY_AMBIENT_MOST=0"

:: --- PR 4a ---
if not defined KLBF_TEX_FIFO set "KLBF_TEX_FIFO=0"

:: --- PR 4b+5 ---
if not defined KLBF_HEAP_SKIP                 set "KLBF_HEAP_SKIP=1"
if not defined VICTORY_TABLE_MEMO             set "VICTORY_TABLE_MEMO=1"
if not defined KLBF_TREE_FIX                  set "KLBF_TREE_FIX=1"

:: --- Pre-flight Verification ---
if not defined VICTORY_EXE (
    echo [ERROR] victory.exe not found in target\release or target\diag.
    echo Build it first with:
    echo   cargo build --release -p victory --features xess
    if not defined VICTORY_NO_PAUSE pause
    exit /b 2
)

if not exist "%VICTORY_EXE%" (
    echo [ERROR] VICTORY_EXE does not exist: %VICTORY_EXE%
    if not defined VICTORY_NO_PAUSE pause
    exit /b 2
)

if not exist "%VICTORY_D3D12_SDK_PATH%\D3D12Core.dll" (
    echo [WARN] D3D12Core.dll not found in: %VICTORY_D3D12_SDK_PATH%
)
if not exist "%VICTORY_DXC_DIR%\dxil.dll" (
    echo [WARN] dxil.dll not found in: %VICTORY_DXC_DIR%
)
if not exist "%VICTORY_DXC_DIR%\dxcompiler.dll" (
    echo [WARN] dxcompiler.dll not found in: %VICTORY_DXC_DIR%
)
if "%VICTORY_XESS%"=="1" (
    if not exist "%VICTORY_XESS_DIR%\libxess.dll" (
        echo [WARN] libxess.dll not found in: %VICTORY_XESS_DIR%
    )
    if not exist "%VICTORY_XESS_DIR%\libxell.dll" (
        echo [WARN] libxell.dll not found in: %VICTORY_XESS_DIR%
    )
    if "%VICTORY_XESS_FG%"=="1" if not exist "%VICTORY_XESS_DIR%\libxess_fg.dll" (
        echo [WARN] libxess_fg.dll not found in: %VICTORY_XESS_DIR%
    )
)

:: --- Log Directory (outside repo so asset policy stays clean) ---
if not defined VICTORY_LOG_DIR set "VICTORY_LOG_DIR=%LOCALAPPDATA%\victory\logs"
if not exist "%VICTORY_LOG_DIR%" mkdir "%VICTORY_LOG_DIR%"
for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'"`) do set "RUN_STAMP=%%T"
if not defined RUN_STAMP set "RUN_STAMP=latest"

if "%PREBUILD_MODE%"=="1" goto :do_prebuild

if not exist "%GAME_EXE%" (
    echo [ERROR] Title executable not found: %GAME_EXE%
    echo Pass the path as argument 1 or set VICTORY_GAME_EXE / VICTORY_GAME_DIR.
    if not defined VICTORY_NO_PAUSE pause
    exit /b 2
)

set "LOG_FILE=%VICTORY_LOG_DIR%\arc_a580_%RUN_STAMP%.log"

echo ============================================================================
echo [Arc A580] Binary:      %VICTORY_EXE%
echo [Arc A580] Game:        %GAME_EXE% (--console %VICTORY_CONSOLE%)
echo [Arc A580] Agility SDK: %VICTORY_D3D12_SDK_PATH%
echo [Arc A580] DXC:         %VICTORY_DXC_DIR%
echo [Arc A580] XeSS 2 SDK:  %VICTORY_XESS_DIR% (XeSS=%VICTORY_XESS%:%VICTORY_XESS_QUALITY%, XeLL=%VICTORY_XELL%, FG=%VICTORY_XESS_FG%)
echo [Arc A580] Intel Ext:   cached_blob=%VICTORY_INTEL_CACHED_BLOB%/%VICTORY_INTEL_BLOB_STAGE2%, bg_work=%VICTORY_D3D12_BACKGROUND%, throttle=%VICTORY_INTEL_THROTTLE%, single_submit=%VICTORY_WORLD_SINGLE_SUBMIT%
echo [Arc A580] ShaderCfg:   wave=%VICTORY_WAVE_SIZE_MODE%, group_sync=%VICTORY_GROUP_SYNC%, helper_own=%VICTORY_HELPER_OWN%, stride_cbv=%VICTORY_STRIDE_CBV%, opt=%VICTORY_SHADER_OPT%, max_tex_dim=%VICTORY_TEXTURE_MAX_DIM%
echo [Arc A580] Memory PR2:  pool_gate=%VICTORY_POOL_GATE%, staging_kept=%VICTORY_STAGING_KEPT%, shadow_idle=%VICTORY_SHADOW_IDLE_POOL_MB%M, preludes=%VICTORY_MAX_PRELUDES%, dstorage_stg=%VICTORY_DSTORAGE_STAGING_MB%M
echo [Arc A580] CPU PR3:     wc_no_back=%VICTORY_WC_NO_BACK%, wc_stats=%VICTORY_WC_STATS%, reaper=%VICTORY_REAPER%, list_lazy=%KLBF_LIST_LAZY%, refresh_coalesce=%KLBF_REFRESH_COALESCE%, shrink_kept=%KLBF_SHRINK_KEPT%, priority=%KLBF_PRIORITY%
echo [Arc A580] Lighting:    ambient=%VICTORY_AMBIENT% (air=%VICTORY_AMBIENT_AIR%), skip_intro=%VICTORY_SKIP_INTRO%
echo [Arc A580] Crash Diag:  DRED=%VICTORY_D3D12_DRED% (markers=%VICTORY_DRED_MARKERS%), Breadcrumbs=%VICTORY_INTEL_BREADCRUMBS%
echo [Arc A580] Log file:    %LOG_FILE%
echo ============================================================================
echo.

powershell -NoProfile -Command "$ErrorActionPreference = 'Continue'; & $env:VICTORY_EXE run --console $env:VICTORY_CONSOLE $env:GAME_EXE --execute 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $env:LOG_FILE; exit $LASTEXITCODE"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo ============================================================================
echo [Arc A580] Process exited with code %EXIT_CODE%.
echo [Arc A580] Full log:    %LOG_FILE%
echo [Arc A580] Crash dumps: %LOCALAPPDATA%\victory\cache\pipelines
echo ============================================================================
if not defined VICTORY_NO_PAUSE pause
exit /b %EXIT_CODE%

:do_prebuild
if not defined GAME_EXE (
    if defined VICTORY_GAME_DIR (
        set "SHADERS_TARGET=%VICTORY_GAME_DIR%"
        goto :prebuild_target_ok
    )
    echo [ERROR] Pass a shader pack or title directory/executable for --prebuild.
    echo Example: launch_arc_a580.cmd --prebuild-fast ".\title\shaders.rpf"
    if not defined VICTORY_NO_PAUSE pause
    exit /b 2
)
if /i "%GAME_EXE:~-4%"==".rpf" (
    set "SHADERS_TARGET=%GAME_EXE%"
    goto :prebuild_target_ok
)
if exist "%GAME_EXE%\*" (
    set "SHADERS_TARGET=%GAME_EXE%"
    goto :prebuild_target_ok
)
for %%F in ("%GAME_EXE%") do set "GAME_DIR=%%~dpF"
set "SHADERS_TARGET=%GAME_DIR%shaders.rpf"
if not exist "%SHADERS_TARGET%" set "SHADERS_TARGET=%GAME_DIR%"
:prebuild_target_ok
if not defined VICTORY_PREBUILD_SHARDS set "VICTORY_PREBUILD_SHARDS=4"
if not defined VICTORY_PREBUILD_JOBS (
    if "%VICTORY_PREBUILD_SHARDS%"=="1" (
        set "VICTORY_PREBUILD_JOBS=6"
    ) else (
        set "VICTORY_PREBUILD_JOBS=3"
    )
)
if not defined VICTORY_PREBUILD_TIMEOUT_S set "VICTORY_PREBUILD_TIMEOUT_S=240"
set "VICTORY_INTEL_BLOB_STAGE2=%PREBUILD_STAGE2%"
set "LOG_BASE=%VICTORY_LOG_DIR%\arc_a580_prebuild_%RUN_STAMP%"
set "LOG_FILE=%LOG_BASE%.log"
set /a PREBUILD_ATTEMPT=1
set /a PREBUILD_MAX_ATTEMPTS=10

echo ============================================================================
echo [Arc A580 PREBUILD] Binary:    %VICTORY_EXE%
echo [Arc A580 PREBUILD] Target:    %SHADERS_TARGET% (shards=%VICTORY_PREBUILD_SHARDS%, jobs/shard=%VICTORY_PREBUILD_JOBS%, early_only=%PREBUILD_EARLY_ONLY%, timeout=%VICTORY_PREBUILD_TIMEOUT_S%s)
echo [Arc A580 PREBUILD] ShaderCfg: wave=%VICTORY_WAVE_SIZE_MODE%, group_sync=%VICTORY_GROUP_SYNC%, helper_own=%VICTORY_HELPER_OWN%, stride_cbv=%VICTORY_STRIDE_CBV%, opt=%VICTORY_SHADER_OPT%
echo [Arc A580 PREBUILD] Cache:     cached_blob=%VICTORY_INTEL_CACHED_BLOB%/%VICTORY_INTEL_BLOB_STAGE2%
echo [Arc A580 PREBUILD] Log:       %LOG_BASE%*.log
echo ============================================================================
echo.

if not "%VICTORY_PREBUILD_SHARDS%"=="1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\scripts\prebuild_shards.ps1" ^
        -VictoryExe "%VICTORY_EXE%" ^
        -ShadersTarget "%SHADERS_TARGET%" ^
        -LogBase "%LOG_BASE%" ^
        -Shards %VICTORY_PREBUILD_SHARDS% ^
        -JobsPerShard %VICTORY_PREBUILD_JOBS% ^
        -EarlyOnly %PREBUILD_EARLY_ONLY% ^
        -MaxAttempts %PREBUILD_MAX_ATTEMPTS%
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :prebuild_done
)

:prebuild_retry
powershell -NoProfile -Command "$ErrorActionPreference = 'Continue'; $a = @('translate', '--cache', '--pipelines', '--jobs', $env:VICTORY_PREBUILD_JOBS); if ($env:PREBUILD_EARLY_ONLY -eq '1') { $a += '--early-only' }; $a += $env:SHADERS_TARGET; & $env:VICTORY_EXE @a 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $env:LOG_FILE -Append; exit $LASTEXITCODE"
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%"=="3" (
    if %PREBUILD_ATTEMPT% LSS %PREBUILD_MAX_ATTEMPTS% (
        set /a PREBUILD_ATTEMPT+=1
        goto :prebuild_resume_msg
    )
)
goto :prebuild_done

:prebuild_resume_msg
echo.
echo [Arc A580 PREBUILD] Watchdog caught an IGC hang and recorded it in warm-bad.txt; resuming attempt %PREBUILD_ATTEMPT%/%PREBUILD_MAX_ATTEMPTS%...
goto :prebuild_retry

:prebuild_done
echo.
echo [Arc A580 PREBUILD] Finished with code %EXIT_CODE%. Logs: %LOG_BASE%*.log
if not defined VICTORY_NO_PAUSE pause
exit /b %EXIT_CODE%
