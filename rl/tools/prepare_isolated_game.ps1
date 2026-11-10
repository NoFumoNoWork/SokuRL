param([Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference='Stop'
Import-Module "$PSHOME/Modules/Microsoft.PowerShell.Utility/Microsoft.PowerShell.Utility.psd1"
$root=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$source=Join-Path $root 'th123_jp'
$destination=[IO.Path]::GetFullPath($Destination)
if(-not $destination.StartsWith('P:\SokuRL\',[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $destination)){throw 'Fresh P:\SokuRL private game directory required; D: game copies are disabled'}
$files=@(Get-ChildItem -LiteralPath $source -File | Where-Object {$_.Name -notlike '*.bak*'})
foreach($folder in @('modules','profile','th105')){
 $files+=@(Get-ChildItem -LiteralPath (Join-Path $source $folder) -File -Recurse)
}
if(@($files|Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint }).Count){throw 'Do not clone reparse-point files'}
$bytes=($files|Measure-Object -Property Length -Sum).Sum
$free=(Get-PSDrive -Name ([IO.Path]::GetPathRoot($destination).Substring(0,1))).Free
if($free -lt ($bytes+5GB)){throw 'Insufficient disk for private copy and training reserve'}
New-Item -ItemType Directory -Path $destination|Out-Null
$manifest=@()
# Serialize mutable launch settings with the Platform launcher. Static DAT
# copies are outside this lock so an existing worker restart is not delayed.
$mutex=[Threading.Mutex]::new($false,'Local\SokuRLVsLaunchConfig')
foreach($group in @($false,$true)){
 $locked=$false
 try{
  if($group){$locked=$mutex.WaitOne(180000);if(-not $locked){throw 'Launch configuration lock busy'}}
  foreach($file in $files){
   $mutable=$file.Extension -in @('.ini','.pf') -or $file.Name -eq 'config123.dat'
   if($mutable -ne $group){continue}
   $relative=$file.FullName.Substring($source.Length+1)
   $target=Join-Path $destination $relative
   New-Item -ItemType Directory -Path (Split-Path $target -Parent) -Force|Out-Null
   $hash=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
   Copy-Item -LiteralPath $file.FullName -Destination $target
   if((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $hash){throw "Clone mismatch: $relative"}
   $manifest+=@{path=$relative;bytes=$file.Length;sha256=$hash}
  }
 }finally{if($locked){$mutex.ReleaseMutex()}}
}
$mutex.Dispose()
# Rewrite only this private text configuration so TH105 assets are also local.
$config=Join-Path $destination 'configex123.ini'
$original=[IO.File]::ReadAllBytes($config)
$encoding=[Text.Encoding]::GetEncoding(28591)
$text=$encoding.GetString($original)
$oldPath=Join-Path $source 'th105';$newPath=Join-Path $destination 'th105'
if(-not $text.Contains($oldPath)){throw 'Unrecognized TH105 path; no guessed rewrite'}
[IO.File]::WriteAllBytes($config,$encoding.GetBytes($text.Replace($oldPath,$newPath)))
@{status='PASS_PRIVATE_GAME_COPY';source=$source;destination=$destination;bytes=$bytes;
 files=$manifest;private_config_change=@{path='configex123.ini';sha256=(Get-FileHash $config -Algorithm SHA256).Hash};
 original_game_modified=$false;copied_bridge_sha256=(Get-FileHash "$destination/modules/SokuRLBridge/SokuRLBridge.dll" -Algorithm SHA256).Hash
}|ConvertTo-Json -Depth 6|Set-Content (Join-Path (Split-Path $destination -Parent) 'game-copy.json')
