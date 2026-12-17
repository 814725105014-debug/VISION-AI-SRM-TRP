; VISION AI Windows installer (NSIS 3, Modern UI 2). Built by installer/build_windows.sh.
; Per-user install: no administrator rights needed. Everything (Python, libraries, AI models)
; is inside the installer, so it installs without internet.
; One installer for both cases: on a PC without VISION AI it installs it; on a PC that has it,
; it updates that copy in place (same folder, same shortcuts) and keeps the recorded vehicles,
; photos, settings and accounts, which live in %LOCALAPPDATA%\VISION AI\data.

Unicode true
!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"
!include "Sections.nsh"

!ifndef VERSION
  !define VERSION "0.0.0"
!endif
!ifndef PAYLOAD
  !define PAYLOAD "payload"
!endif
!ifndef OUTFILE
  !define OUTFILE "VISION-AI-Setup.exe"
!endif

!define APP "VISION AI"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\VISION AI"
!define LAUNCHER "$INSTDIR\python\VISION AI.exe"
!define LAUNCH_ARGS "-m vision_ai.desktop"

Name "${APP}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\VISION AI"
InstallDirRegKey HKCU "Software\VISION AI" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
SetCompressorDictSize 64
BrandingText "${APP} ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${APP}"
VIAddVersionKey "FileDescription" "${APP} setup"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "MIT License"

!define MUI_ICON "vision_ai.ico"
!define MUI_UNICON "vision_ai.ico"
!define MUI_WELCOMEFINISHPAGE_BITMAP "welcome.bmp"
!define MUI_UNWELCOMEFINISHPAGE_BITMAP "welcome.bmp"
!define MUI_HEADERIMAGE
!define MUI_HEADERIMAGE_RIGHT
!define MUI_HEADERIMAGE_BITMAP "header.bmp"
!define MUI_HEADERIMAGE_UNBITMAP "header.bmp"
!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_NODESC

!define MUI_WELCOMEPAGE_TITLE "Install ${APP}"
!define MUI_WELCOMEPAGE_TEXT "${APP} reads number plates at the campus gate and keeps an entry and exit log with photos.$\r$\n$\r$\nEverything runs on this PC. No internet connection or administrator rights are needed, and no data leaves this computer.$\r$\n$\r$\nClick Next to continue."
!define MUI_PAGE_CUSTOMFUNCTION_SHOW WelcomeShow
!insertmacro MUI_PAGE_WELCOME
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWhenUpdating
!insertmacro MUI_PAGE_LICENSE "LICENSE.txt"
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWhenUpdating
!insertmacro MUI_PAGE_COMPONENTS
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWhenUpdating
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TITLE "${APP} is installed"
!define MUI_FINISHPAGE_TEXT "Open ${APP} from the desktop or the Start menu. The dashboard opens in its own window. Closing the window keeps the cameras recording; the icon next to the clock opens it again or stops ${APP}.$\r$\n$\r$\nThe first time, the dashboard asks you to create the administrator account."
!define MUI_FINISHPAGE_RUN "${LAUNCHER}"
!define MUI_FINISHPAGE_RUN_PARAMETERS "${LAUNCH_ARGS}"
!define MUI_FINISHPAGE_RUN_TEXT "Start ${APP} now"
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Var OldVersion  ; version already installed on this PC ("" = new install)

Function SkipWhenUpdating
  ; An update keeps the folder, licence acceptance and shortcut choices of the first install.
  ${If} $OldVersion != ""
    Abort
  ${EndIf}
FunctionEnd

Function WelcomeShow
  ${If} $OldVersion != ""
    SendMessage $mui.WelcomePage.Title ${WM_SETTEXT} 0 "STR:Update ${APP}"
    SendMessage $mui.WelcomePage.Text ${WM_SETTEXT} 0 "STR:${APP} $OldVersion is installed on this PC. This setup updates it to version ${VERSION}.$\r$\n$\r$\nRecorded vehicles, photos, settings, cameras and accounts are kept. ${APP} is stopped during the update; start it again on the last page.$\r$\n$\r$\nClick Next to update."
  ${EndIf}
FunctionEnd

Function StopRunning
  ; An older copy that is running would lock its files.
  nsExec::Exec '"$SYSDIR\taskkill.exe" /F /IM "VISION AI.exe"'
  Pop $0
  Sleep 800
FunctionEnd

Function un.StopRunning
  nsExec::Exec '"$SYSDIR\taskkill.exe" /F /IM "VISION AI.exe"'
  Pop $0
  Sleep 800
FunctionEnd

Section "${APP} (required)" SecMain
  SectionIn RO
  Call StopRunning
  ; Replace the program files on upgrade; recorded data lives elsewhere and is kept.
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\models"
  SetOutPath "$INSTDIR"
  File /r "${PAYLOAD}\*.*"
  File "vision_ai.ico"
  WriteUninstaller "$INSTDIR\Uninstall VISION AI.exe"

  CreateDirectory "$SMPROGRAMS\${APP}"
  CreateShortcut "$SMPROGRAMS\${APP}\${APP}.lnk" "${LAUNCHER}" "${LAUNCH_ARGS}" "$INSTDIR\vision_ai.ico" 0
  CreateShortcut "$SMPROGRAMS\${APP}\Uninstall ${APP}.lnk" "$INSTDIR\Uninstall VISION AI.exe"

  WriteRegStr HKCU "Software\VISION AI" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "${APP}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "${APP}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\vision_ai.ico"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall VISION AI.exe"'
  WriteRegStr HKCU "${UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\Uninstall VISION AI.exe" /S'
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKCU "${UNINST_KEY}" "EstimatedSize" "$0"
SectionEnd

Section "Desktop shortcut" SecDesktop
  CreateShortcut "$DESKTOP\${APP}.lnk" "${LAUNCHER}" "${LAUNCH_ARGS}" "$INSTDIR\vision_ai.ico" 0
SectionEnd

Section /o "Start ${APP} when Windows starts" SecStartup
  CreateShortcut "$SMSTARTUP\${APP}.lnk" "${LAUNCHER}" "${LAUNCH_ARGS} --no-browser" "$INSTDIR\vision_ai.ico" 0
SectionEnd

Function .onInit
  ReadRegStr $OldVersion HKCU "${UNINST_KEY}" "DisplayVersion"
  ReadRegStr $0 HKCU "Software\VISION AI" "InstallDir"
  ${If} $OldVersion != ""
  ${AndIf} $0 != ""
  ${AndIf} ${FileExists} "$0\python\VISION AI.exe"
    ; update in place: same folder, and the shortcuts the user chose the first time
    StrCpy $INSTDIR $0
    ${IfNot} ${FileExists} "$DESKTOP\${APP}.lnk"
      !insertmacro UnselectSection ${SecDesktop}
    ${EndIf}
    ${If} ${FileExists} "$SMSTARTUP\${APP}.lnk"
      !insertmacro SelectSection ${SecStartup}
    ${EndIf}
  ${Else}
    StrCpy $OldVersion ""  ; nothing usable installed: a fresh install
  ${EndIf}
FunctionEnd

Section "Uninstall"
  Call un.StopRunning
  Delete "$DESKTOP\${APP}.lnk"
  Delete "$SMSTARTUP\${APP}.lnk"
  RMDir /r "$SMPROGRAMS\${APP}"
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\models"
  Delete "$INSTDIR\vision_ai.ico"
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\Uninstall VISION AI.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINST_KEY}"
  DeleteRegKey HKCU "Software\VISION AI"
  ; Recorded vehicles, photos and accounts are kept unless the user chooses otherwise.
  IfFileExists "$LOCALAPPDATA\VISION AI\data\*.*" 0 done
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 \
    "Also delete the recorded vehicles, photos, settings and accounts?$\r$\n$\r$\nChoose No to keep them for a later reinstall.$\r$\n($LOCALAPPDATA\VISION AI)" \
    /SD IDNO IDNO done
  RMDir /r "$LOCALAPPDATA\VISION AI"
  done:
SectionEnd
