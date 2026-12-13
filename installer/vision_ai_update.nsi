; VISION AI update (NSIS 3, Modern UI 2). Built by installer/build_update.sh.
; For a PC where VISION AI is already installed: replaces only the VISION AI program code (and
; the models that ship inside it). Python, libraries, the downloaded AI models, recorded
; vehicles, photos, cameras, accounts and settings are all kept.

Unicode true
!include "MUI2.nsh"

!ifndef VERSION
  !define VERSION "0.0.0"
!endif
!ifndef PAYLOAD
  !define PAYLOAD "update"
!endif
!ifndef OUTFILE
  !define OUTFILE "VISION-AI-Update.exe"
!endif

!define APP "VISION AI"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\VISION AI"
!define LAUNCHER "$INSTDIR\python\VISION AI.exe"
!define LAUNCH_ARGS "-m vision_ai.desktop"
!define SITE "$INSTDIR\python\Lib\site-packages"

Name "${APP} ${VERSION} update"
OutFile "${OUTFILE}"
InstallDirRegKey HKCU "Software\VISION AI" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
BrandingText "${APP} ${VERSION} update"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${APP}"
VIAddVersionKey "FileDescription" "${APP} update"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "MIT License"

!define MUI_ICON "vision_ai.ico"
!define MUI_WELCOMEFINISHPAGE_BITMAP "welcome.bmp"
!define MUI_HEADERIMAGE
!define MUI_HEADERIMAGE_RIGHT
!define MUI_HEADERIMAGE_BITMAP "header.bmp"
!define MUI_ABORTWARNING

!define MUI_WELCOMEPAGE_TITLE "Update ${APP} to ${VERSION}"
!define MUI_WELCOMEPAGE_TEXT "This updates the ${APP} already installed on this PC.$\r$\n$\r$\nRecorded vehicles, photos, cameras, accounts and settings are kept. ${APP} is stopped while the update is copied and can be started again at the end.$\r$\n$\r$\nNo internet connection or administrator rights are needed.$\r$\n$\r$\nClick Next to continue."
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TITLE "${APP} is updated to ${VERSION}"
!define MUI_FINISHPAGE_TEXT "Open ${APP} as before, from the desktop or the Start menu."
!define MUI_FINISHPAGE_RUN "${LAUNCHER}"
!define MUI_FINISHPAGE_RUN_PARAMETERS "${LAUNCH_ARGS}"
!define MUI_FINISHPAGE_RUN_TEXT "Start ${APP} now"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_LANGUAGE "English"

Function .onInit
  ReadRegStr $INSTDIR HKCU "Software\VISION AI" "InstallDir"
  StrCmp $INSTDIR "" notinstalled
  IfFileExists "$INSTDIR\python\python.exe" 0 notinstalled
  IfFileExists "${SITE}\vision_ai\__init__.py" 0 notinstalled
  Return
  notinstalled:
    MessageBox MB_OK|MB_ICONEXCLAMATION "${APP} is not installed on this PC.$\r$\n$\r$\nRun VISION-AI-Setup.exe instead: it installs everything."
    Abort
FunctionEnd

Section "Update"
  ; A running copy would lock its files.
  nsExec::Exec '"$SYSDIR\taskkill.exe" /F /IM "VISION AI.exe"'
  Pop $0
  Sleep 800
  ; Replace the program code only. The old package metadata goes too, so exactly one version is
  ; installed.
  RMDir /r "${SITE}\vision_ai"
  RMDir /r "${SITE}\fast_alpr"
  FindFirst $0 $1 "${SITE}\vision_ai-*.dist-info"
  loop:
    StrCmp $1 "" done
    RMDir /r "${SITE}\$1"
    FindNext $0 $1
    Goto loop
  done:
  FindClose $0
  SetOutPath "${SITE}"
  File /r "${PAYLOAD}\*.*"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
SectionEnd
