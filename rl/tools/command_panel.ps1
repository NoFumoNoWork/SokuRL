param([switch]$Smoke,[string]$Output)
$ErrorActionPreference='Stop'
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
Set-Location -LiteralPath $root
if(-not $Output){$Output=Join-Path $root ('rl/runs/command-panel-'+(Get-Date -Format 'yyyyMMdd-HHmmss'))}
$Output=[IO.Path]::GetFullPath($Output)
$allowed=[IO.Path]::GetFullPath((Join-Path $root 'rl/runs'))+[IO.Path]::DirectorySeparatorChar
if(-not $Output.StartsWith($allowed,[StringComparison]::OrdinalIgnoreCase)){throw 'Output must be under project rl/runs'}
if(Test-Path -LiteralPath $Output){throw 'Preserve existing session: choose a new Output'}
New-Item -ItemType Directory -Path "$Output/temp"|Out-Null
$beforeTemp=$env:TEMP;$beforeTmp=$env:TMP
try{
 $env:TEMP="$Output/temp";$env:TMP=$env:TEMP
 $arguments=@('-B','rl/run.py','command_panel','--output',"$Output/session")
 if($Smoke){$arguments+='--smoke'}
 & "$root/.venv/python.exe" @arguments *> "$Output/console.log"
 if(-not $?){throw "Panel failed: $Output/console.log"}
}finally{$env:TEMP=$beforeTemp;$env:TMP=$beforeTmp}
