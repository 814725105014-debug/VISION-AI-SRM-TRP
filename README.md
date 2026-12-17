# VISION AI: setup files for Windows

| File | Use it when | Size |
|---|---|---|
| [VISION-AI-Setup-0.12.1.exe](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.12.1.exe) | Always works: installs VISION AI, or **updates** the copy already on the PC (recorded vehicles, photos, cameras, users and settings are kept) | 97 MB |
| [VISION-AI-Update-0.12.1.exe](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Update-0.12.1.exe) | Faster update of a PC that already has VISION AI 0.8 or later (program files only) | 7 MB |

Older versions, kept so earlier links work: [VISION-AI-Setup-0.12.0.exe](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.12.0.exe), [VISION-AI-Setup-0.11.0.exe](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.11.0.exe), [VISION-AI-Setup-0.10.0.exe](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.10.0.exe), [VISION-AI-Setup-0.9.0.exe](https://github.com/814725105014-debug/VISION-AI-SRM-TRP/raw/downloads/VISION-AI-Setup-0.9.0.exe).

Windows 10/11, 64-bit. No internet or administrator rights needed. Windows may say *"Windows
protected your PC"* because the files are not signed: click **More info → Run anyway**.

Check a download (PowerShell): `Get-FileHash .\VISION-AI-Setup-0.12.1.exe` must match the
`.sha256` file next to it.

The source code, guides and release notes are on the
[main branch](https://github.com/814725105014-debug/VISION-AI-SRM-TRP) (see `START_HERE.md` and
`docs/reports/VISION_AI_v0.11_Update.md`). These files are built from it with
`installer/build_windows.sh` and `installer/build_update.sh`.
