param(
    [string]$Checkpoint,
    [string]$Environment,
    [ValidateRange(0,19)][int]$HumanCharacter = 1,
    [ValidateSet(0,1)][int]$AISeat = 0,
    [switch]$Sample
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (-not $Checkpoint) {
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.Title = 'Choose a current 1547D PPO checkpoint'
    $dialog.Filter = 'PPO checkpoint (*.zip)|*.zip'
    $dialog.InitialDirectory = 'P:\SokuRL\runs'
    if ($dialog.ShowDialog() -ne 'OK') { return }
    $Checkpoint = $dialog.FileName
}
$arguments = @('-B', '-X', 'utf8', (Join-Path $projectRoot 'platform\tools\human_vs_policy.py'), '--checkpoint', $Checkpoint,
    '--human-character', $HumanCharacter, '--ai-seat', $AISeat)
if ($Environment) { $arguments += @('--environment', $Environment) }
if ($Sample) { $arguments += '--sample' }
& (Join-Path $projectRoot '.venv\python.exe') @arguments
if ($LASTEXITCODE -ne 0) { throw "Human match failed, exit code $LASTEXITCODE. See the P:\SokuRL\runs\human-match-* report." }
