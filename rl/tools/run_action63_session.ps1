param(
 [Parameter(Mandatory=$true)][ValidateSet('Smoke','Train')][string]$Mode,
 [Parameter(Mandatory=$true)][string]$Output,
 [Parameter(Mandatory=$true)][string]$Config,
 [string]$SmokeReport,
 [string]$ResumeBundle,
 [string]$InitialPolicy,
 [ValidateRange(1,800)][int]$StudentGames=800,
 [switch]$DisableTeacher,
 [int]$MaxCycles=0,
 [string]$StopFile
)
$ErrorActionPreference='Stop'
Import-Module "$PSHOME/Modules/Microsoft.PowerShell.Utility/Microsoft.PowerShell.Utility.psd1" -ErrorAction Stop
$root=Split-Path $PSScriptRoot -Parent | Split-Path -Parent
Set-Location $root
$out=if([IO.Path]::IsPathRooted($Output)){[IO.Path]::GetFullPath($Output)}else{[IO.Path]::GetFullPath((Join-Path $root $Output))}
if(-not $out.StartsWith("$root\rl\runs\",[StringComparison]::OrdinalIgnoreCase) -or (Test-Path $out)){throw 'Fresh rl/runs output required'}
if(Get-Process th123 -ErrorAction SilentlyContinue){throw 'Existing game; deployment blocked'}
$gate=Get-Content "$root/rl/runs/action63-validation-20261024/native/report.json" -Raw|ConvertFrom-Json
if($gate.status -ne 'PASS_ALL_ENABLED_COMMANDS' -or $gate.enabled_cases -ne 108){throw 'Native command gate not passed'}
if($Mode -eq 'Train'){
 if(-not $SmokeReport){throw 'A completed joint smoke report is required'}
 $smoke=Get-Content $SmokeReport -Raw|ConvertFrom-Json
 if($DisableTeacher){
  if($smoke.status -ne 'PASS_BOUNDED_PURE_PPO_SMOKE' -or $smoke.bc_updates -ne 0 -or $smoke.teacher_guidance_enabled -ne $false){throw 'Pure PPO smoke gate not passed'}
 }elseif($smoke.status -ne 'PASS_BOUNDED_JOINT_SMOKE' -or $smoke.bc_updates -lt 1){throw 'Joint smoke gate not passed'}
}
New-Item -ItemType Directory "$out/settings" -Force|Out-Null
Import-Module "$root/platform/tools/BridgeDeployment.psm1" -Force
$files=@('config123.dat')+@(Get-ChildItem "$root/th123_jp/modules" -Recurse -Filter *.ini | ForEach-Object {$_.FullName.Substring("$root/th123_jp/".Length).Replace('\','/')})
$manifest=@();$i=0
foreach($relative in $files){
 $path=Join-Path "$root/th123_jp" $relative
 if(Test-Path -LiteralPath $path){
  $backup="$out/settings/$i.bin";Copy-Item -LiteralPath $path -Destination $backup
  $manifest+=@{path=$path;backup=$backup;hash=(Get-FileHash $path -Algorithm SHA256).Hash};$i++
 }
}
$manifest|ConvertTo-Json|Set-Content "$out/settings.json"
$env:TEMP=$env:TMP="$out/settings"
$failure=$null
try {
 Invoke-BridgeSession -GameDirectory "$root/th123_jp" -Dll "$root/platform/build/bridge/Release/SokuRLBridge.dll" -EvidenceDirectory "$out/deployment" -Action {
  $arguments=@('-B','rl/run.py','train_action63','--config',$Config,'--output',"$out/train",'--seed','20261024','--max-cycles')
  if($Mode -eq 'Train'){
   if(-not $MaxCycles){$MaxCycles=3000}
   $arguments+=@([string]$MaxCycles,'--student-games',[string]$StudentGames)
  }else{
   if(-not $MaxCycles){$MaxCycles=2}
   $arguments+=[string]$MaxCycles
  }
  if($ResumeBundle){$arguments+=@('--resume-bundle',$ResumeBundle)}
  if($InitialPolicy){$arguments+=@('--initial-policy',$InitialPolicy)}
  if($StopFile){$arguments+=@('--stop-file',$StopFile)}
  if($DisableTeacher){$arguments+='--disable-teacher'}
  @{pid=$PID;mode=$Mode;command=(@("$root/.venv/python.exe")+$arguments)}|ConvertTo-Json -Depth 5|Set-Content "$out/launch.json"
  & "$root/.venv/python.exe" @arguments *> "$out/console.log"
  if($LASTEXITCODE){throw 'Action63 session failed; see console.log'}
 }
} catch {$failure=$_} finally {
 if(Get-Process th123 -ErrorAction SilentlyContinue){throw 'Game still live; do not restore settings or proceed'}
 foreach($entry in $manifest){
  if((Get-FileHash $entry.backup -Algorithm SHA256).Hash -ne $entry.hash){throw 'Settings backup damaged'}
  if((Get-FileHash $entry.path -Algorithm SHA256).Hash -ne $entry.hash){Copy-Item -LiteralPath $entry.backup -Destination $entry.path -Force}
  if((Get-FileHash $entry.path -Algorithm SHA256).Hash -ne $entry.hash){throw 'Settings restore mismatch'}
 }
 @{settings_restored=$true;failure=[string]$failure}|ConvertTo-Json|Set-Content "$out/restoration.json"
}
if($failure){throw $failure}
