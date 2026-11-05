param([string]$Output)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
if(-not $Output){$Output=Join-Path $root ('rl/runs/command-practice-'+(Get-Date -Format 'yyyyMMdd-HHmmss-fff'))}
$out=[IO.Path]::GetFullPath($Output)
$allowed=[IO.Path]::GetFullPath((Join-Path $root 'rl/runs'))+[IO.Path]::DirectorySeparatorChar
if(-not $out.StartsWith($allowed,[StringComparison]::OrdinalIgnoreCase)){throw 'Output must be inside rl/runs'}
if(Test-Path -LiteralPath $out){throw 'Preserve existing run: use a new Output'}
Set-Location $root
if(Get-Process th123 -ErrorAction SilentlyContinue){throw 'Existing game: no deployment'}
Import-Module "$root/platform/tools/BridgeDeployment.psm1" -Force
New-Item -ItemType Directory "$out/settings","$out/temp"|Out-Null
$files=@("$root/th123_jp/config123.dat")+@(Get-ChildItem "$root/th123_jp/modules" -Recurse -Filter *.ini | Select-Object -ExpandProperty FullName)
$manifest=@();$i=0
foreach($path in $files){
 if(Test-Path -LiteralPath $path){
  $backup="$out/settings/$i.bin";Copy-Item -LiteralPath $path -Destination $backup
  $hash=(Get-FileHash $path -Algorithm SHA256).Hash
  if((Get-FileHash $backup -Algorithm SHA256).Hash -ne $hash){throw 'Backup hash mismatch'}
  $manifest+=@{path=$path;backup=$backup;hash=$hash};$i++
 }
}
$manifest|ConvertTo-Json|Set-Content "$out/settings.json"
$savedEnv=@{}
foreach($name in @('TEMP','TMP','SOKURL_NATIVE_INPUT_COUNTERS','SOKURL_COMBAT_EVENTS','SOKURL_HEADLESS_RENDER','SOKURL_UNLIMITED_PACING','SOKURL_CAPTURE_IMAGES','SOKURL_NATIVE_TRACE','SOKURL_VS_BOOTSTRAP','SOKURL_COMPACT_OBSERVATION')){
 $savedEnv[$name]=[Environment]::GetEnvironmentVariable($name,'Process')
}
$env:TEMP="$out/temp";$env:TMP=$env:TEMP
$env:SOKURL_NATIVE_INPUT_COUNTERS='1';$env:SOKURL_COMBAT_EVENTS='1'
$env:SOKURL_HEADLESS_RENDER='0';$env:SOKURL_UNLIMITED_PACING='0'
$env:SOKURL_CAPTURE_IMAGES='0';$env:SOKURL_NATIVE_TRACE='0'
$env:SOKURL_VS_BOOTSTRAP='0';$env:SOKURL_COMPACT_OBSERVATION='0'
$errorRecord=$null
try{
 Invoke-BridgeSession -GameDirectory "$root/th123_jp" -Dll "$root/platform/build/bridge/Release/SokuRLBridge.dll" -EvidenceDirectory "$out/deployment" -Action {
  & "$root/.venv/python.exe" -B "$root/rl/tools/command_practice.py" --output "$out" *> "$out/console.log"
  if($LASTEXITCODE){throw 'Interactive session ended with error; preserve logs'}
 }
}catch{$errorRecord=$_}finally{
 foreach($name in $savedEnv.Keys){[Environment]::SetEnvironmentVariable($name,$savedEnv[$name],'Process')}
 if(Get-Process th123 -ErrorAction SilentlyContinue){throw 'Game still live; settings restoration deferred'}
 foreach($entry in $manifest){
  if((Get-FileHash $entry.backup -Algorithm SHA256).Hash -ne $entry.hash){throw 'Backup damaged'}
  if((Get-FileHash $entry.path -Algorithm SHA256).Hash -ne $entry.hash){Copy-Item -LiteralPath $entry.backup -Destination $entry.path -Force}
  if((Get-FileHash $entry.path -Algorithm SHA256).Hash -ne $entry.hash){throw 'Restore mismatch'}
 }
 @{settings_restored=$true;error=[string]$errorRecord}|ConvertTo-Json|Set-Content "$out/restored.json"
}
if($errorRecord){throw $errorRecord}
