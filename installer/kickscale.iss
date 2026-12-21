#ifndef AppVer
#define AppVer "0.1.2"
#endif
#ifndef CRT
#define CRT "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Redist\MSVC\14.51.36231\x64\Microsoft.VC145.CRT"
#endif

[Setup]
AppId={{6F2B1C4E-8A3D-4E5B-9C7F-1D2E3A4B5C6D}
AppName=KICK Scale
AppVersion={#AppVer}
DefaultDirName={autopf}\kickscale
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\target\installer
OutputBaseFilename=kickscale-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
SetupIconFile=..\assets\icon.ico
UninstallDisplayIcon={app}\kickscale.exe

[Languages]
Name: "vi"; MessagesFile: "Vietnamese.isl"

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\target\release\kickscale.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\release\DirectML.dll"; DestDir: "{app}"; Flags: ignoreversion
; ponytail: CRT để cạnh exe, máy thiếu VC++ redist vẫn chạy
Source: "{#CRT}\vcruntime140.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#CRT}\vcruntime140_1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#CRT}\msvcp140.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#CRT}\msvcp140_1.dll"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\KICK Scale"; Filename: "{app}\kickscale.exe"
Name: "{autodesktop}\KICK Scale"; Filename: "{app}\kickscale.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\kickscale.exe"; Description: "{cm:LaunchProgram,KICK Scale}"; Flags: nowait postinstall skipifsilent
Filename: "{app}\kickscale.exe"; Flags: nowait postinstall skipifnotsilent
