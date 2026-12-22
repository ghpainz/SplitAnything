# Builds dist\SplitAnything-Setup.exe. Needs nothing but Windows itself.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$fx = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319"
$dist = Join-Path $root 'dist'
$work = Join-Path ([IO.Path]::GetTempPath()) ("sa-build-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $dist, "$work\app" | Out-Null
try {
    Copy-Item "$root\splitanything" "$work\app\splitanything" -Recurse
    Get-ChildItem "$work\app" -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force
    Copy-Item "$root\requirements.txt", "$root\README.md", "$root\LICENSE", "$root\THIRD_PARTY.md" "$work\app"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::CreateFromDirectory("$work\app", "$work\app.zip")
    $out = Join-Path $dist 'SplitAnything-Setup.exe'
    & "$fx\csc.exe" /nologo /codepage:65001 /target:winexe /platform:x64 /optimize+ "/out:$out" `
        "/win32icon:$root\splitanything\web\icon.ico" "/resource:$work\app.zip,app.zip" "/resource:$PSScriptRoot\Setup.xaml,Setup.xaml" `
        "/lib:$fx,$fx\WPF" /r:WindowsBase.dll /r:PresentationCore.dll /r:PresentationFramework.dll /r:System.Xaml.dll `
        /r:System.dll /r:System.Core.dll /r:Microsoft.CSharp.dll /r:System.IO.Compression.dll /r:System.IO.Compression.FileSystem.dll `
        "$PSScriptRoot\Setup.cs"
    if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
    Get-Item $out | Select-Object Name, Length
} finally { Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue }
