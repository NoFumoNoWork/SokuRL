param(
 [Parameter(Mandatory=$true)][ValidateSet('Smoke','Train')][string]$Mode,
 [Parameter(Mandatory=$true)][string]$GameDirectory,
 [Parameter(Mandatory=$true)][string]$Output,
 [Parameter(Mandatory=$true)][string]$Config,
 [string]$SmokeReport,
 [string]$ResumeBundle,
 [string]$InitialPolicy,
 [switch]$EnableTeacher,
 [switch]$NormalizedResidual,
 [switch]$AttackEntryReward,
 [ValidateRange(1,1000)][int]$StudentGames=500,
 [ValidateRange(1,100)][double]$AttackBCWeight=10,
 [ValidateRange(1,100)][double]$ReactionBCWeight=10
)
$ErrorActionPreference='Stop'
if($ResumeBundle -and $InitialPolicy){throw 'Choose exact resume or explicit new-phase initial policy, not both'}
Import-Module "$PSHOME/Modules/Microsoft.PowerShell.Utility/Microsoft.PowerShell.Utility.psd1"
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location $root
$game=[IO.Path]::GetFullPath($GameDirectory);$out=[IO.Path]::GetFullPath($Output)
if(-not $game.StartsWith('P:\SokuRL\',[StringComparison]::OrdinalIgnoreCase)){throw 'Private games must be on P:'}
if(-not ($out.StartsWith("$root\rl\runs\",[StringComparison]::OrdinalIgnoreCase) -or $out.StartsWith('P:\SokuRL\runs\',[StringComparison]::OrdinalIgnoreCase))){throw 'Dedicated run output required'}
if(Test-Path -LiteralPath $out){throw 'Preserve existing run'}
if(-not (Test-Path -LiteralPath (Join-Path (Split-Path $game -Parent) 'game-copy.json'))){throw 'Audited private game copy required'}
$exe=Join-Path $game 'th123.exe'
if(Get-Process th123 -ErrorAction SilentlyContinue|Where-Object {$_.Path -eq $exe}){throw 'Private game directory already in use'}
$bridge=Join-Path $game 'modules/SokuRLBridge/SokuRLBridge.dll'
$bridgeHash=(Get-FileHash $bridge -Algorithm SHA256).Hash
if($bridgeHash -ne (Get-FileHash "$root/platform/build/bridge/Release/SokuRLBridge.dll" -Algorithm SHA256).Hash){throw 'Private Bridge differs from tested build'}
if($Mode -eq 'Train'){
 $smoke=Get-Content $SmokeReport -Raw|ConvertFrom-Json
 if(-not $smoke.actor_state_residual_enabled -or $smoke.worker_game_directory -ne $game){throw 'Residual private-game smoke identity not passed'}
 if($NormalizedResidual -and $smoke.actor_state_residual_schema -ne 'actor_current_state_residual_v2'){throw 'Normalized residual v2 native smoke required'}
 if(-not $NormalizedResidual -and $smoke.actor_state_residual_schema -eq 'actor_current_state_residual_v2'){throw 'v2 smoke cannot authorize legacy residual training'}
 if($AttackEntryReward -and ($smoke.attack_entry_reward.schema -ne 'attack_choice_native_entry_v1' -or
     $smoke.attack_entry_reward.attempt_hp -ne 25 -or $smoke.attack_entry_reward.entry_hp -ne 100)){
  throw 'New native attack-entry reward requires matching smoke'
 }
 if(-not $AttackEntryReward -and $null -ne $smoke.attack_entry_reward){throw 'Reward smoke cannot authorize the old reward phase'}
 if($EnableTeacher){
  if($null -ne $smoke.teacher_bc_weighting){
   if($smoke.teacher_bc_weighting.attack_bc_weight -ne $AttackBCWeight -or
      $smoke.teacher_bc_weighting.reaction_bc_weight -ne $ReactionBCWeight){throw 'Teacher weighting smoke mismatch'}
  }elseif($AttackBCWeight -ne 10 -or $ReactionBCWeight -ne 10){throw 'Matching teacher weight smoke required'}
  if($smoke.status -ne 'PASS_BOUNDED_JOINT_SMOKE' -or $smoke.teacher_guidance_enabled -ne $true -or $smoke.bc_updates -lt 1){throw 'Guided residual smoke gate not passed'}
 }elseif($smoke.status -ne 'PASS_BOUNDED_PURE_PPO_SMOKE' -or $smoke.bc_updates -ne 0 -or $smoke.teacher_guidance_enabled -ne $false){throw 'Pure residual smoke gate not passed'}
}
New-Item -ItemType Directory -Path "$out/settings"|Out-Null
$settings=@(Get-Item "$game/config123.dat")+@(Get-ChildItem "$game/modules" -Filter *.ini -Recurse -File)
$backups=@();$i=0
foreach($file in $settings){
 $backup="$out/settings/$i.bin";Copy-Item -LiteralPath $file.FullName -Destination $backup
 $backups+=@{path=$file.FullName;backup=$backup;sha256=(Get-FileHash $backup -Algorithm SHA256).Hash};$i++
}
$backups|ConvertTo-Json|Set-Content "$out/settings.json"
$env:SOKURL_GAME_DIR=$game;$env:TEMP=$env:TMP="$out/settings"
$arguments=@('-B','rl/run.py','train_action63','--config',$Config,'--output',"$out/train",'--seed','20261024',
 '--game-directory',$game,'--stop-file',"$out/STOP",'--max-cycles')
if($Mode -eq 'Train'){$arguments+=@('3000','--student-games',[string]$StudentGames)}else{$arguments+='2'}
if($NormalizedResidual){$arguments+='--actor-state-residual-v2'}else{$arguments+='--actor-state-residual'}
if(-not $EnableTeacher){$arguments+='--disable-teacher'}
$arguments+=@('--attack-bc-weight',$AttackBCWeight.ToString([Globalization.CultureInfo]::InvariantCulture),
 '--reaction-bc-weight',$ReactionBCWeight.ToString([Globalization.CultureInfo]::InvariantCulture))
if($ResumeBundle){$arguments+=@('--resume-bundle',$ResumeBundle)}
if($InitialPolicy){$arguments+=@('--initial-policy',$InitialPolicy)}
if($AttackEntryReward){$arguments+='--attack-entry-reward'}
@{pid=$PID;mode=$Mode;game=$game;command=@("$root/.venv/python.exe")+$arguments}|ConvertTo-Json -Depth 5|Set-Content "$out/launch.json"
$failure=$null
& "$root/.venv/python.exe" -B "$root/rl/tools/runtime_storage.py" register $game $PID
if($LASTEXITCODE){throw 'Private archive cleanup registration failed'}
try{
 & "$root/.venv/python.exe" @arguments *> "$out/console.log"
 if($LASTEXITCODE){throw 'Isolated training failed; see console.log'}
}catch{$failure=$_}finally{
 if(Get-Process th123 -ErrorAction SilentlyContinue|Where-Object {$_.Path -eq $exe}){throw 'Owned private game still live; restoration blocked'}
 foreach($entry in $backups){
  if((Get-FileHash $entry.backup -Algorithm SHA256).Hash -ne $entry.sha256){throw 'Private settings backup damaged'}
  Copy-Item -LiteralPath $entry.backup -Destination $entry.path -Force
  if((Get-FileHash $entry.path -Algorithm SHA256).Hash -ne $entry.sha256){throw 'Private settings restoration failed'}
 }
 if((Get-FileHash $bridge -Algorithm SHA256).Hash -ne $bridgeHash){throw 'Private Bridge unexpectedly changed'}
 @{private_settings_restored=$true;private_bridge_unchanged=$true;original_game_modified=$false;failure=[string]$failure}|ConvertTo-Json|Set-Content "$out/restoration.json"
 & "$root/.venv/python.exe" -B "$root/rl/tools/runtime_storage.py" finish "$game/private-runtime-owner.json"
 if($LASTEXITCODE){throw 'Private archive cleanup not confirmed; preserve cleanup log'}
}
if($failure){throw $failure}
