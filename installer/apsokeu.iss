#ifndef AppVer
#define AppVer "0.1.0"
#endif
#ifndef CRT
#define CRT "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Redist\MSVC\14.51.36231\x64\Microsoft.VC145.CRT"
#endif

[Setup]
AppId={{6F2B1C4E-8A3D-4E5B-9C7F-1D2E3A4B5C6D}
AppName=apsokeu
AppVersion={#AppVer}
DefaultDirName={autopf}\apsokeu
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\target\installer
OutputBaseFilename=apsokeu-setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\apsokeu.exe

[Languages]
Name: "vi"; MessagesFile: "Vietnamese.isl"

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\target\release\apsokeu.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\release\DirectML.dll"; DestDir: "{app}"; Flags: ignoreversion
; ponytail: CRT để cạnh exe, máy thiếu VC++ redist vẫn chạy
Source: "{#CRT}\vcruntime140.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#CRT}\vcruntime140_1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#CRT}\msvcp140.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#CRT}\msvcp140_1.dll"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\apsokeu"; Filename: "{app}\apsokeu.exe"
Name: "{autodesktop}\apsokeu"; Filename: "{app}\apsokeu.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\apsokeu.exe"; Description: "{cm:LaunchProgram,apsokeu}"; Flags: nowait postinstall skipifsilent
