# VISION AI 0.14.1 — Firebase staff roles and blur-aware OCR

## Changes

- Administrators can provision staff email/password accounts directly in Firebase Authentication. Firebase sends email verification; the app stores only the Firebase UID, role, disabled state, and a random unusable local password hash. A verified email plus an administrator-approved UID is required to sign in.
- Roles are installation-local permissions. Security accounts can view, operators can also review, and only the fixed Firebase administrator UID is an administrator. Disabled accounts lose active local sessions. Admins can send Firebase password-reset emails.
- Camera, AI, detection, storage, and retention settings are shared by everyone using the same installation; roles do not create separate device profiles.
- Soft plate crops get an additional OCR view enlarged 2× with Lanczos interpolation and a mild unsharp mask. The original crop remains a candidate. Batch scan exports each preprocessing-view candidate with confidence and format diagnostics for review, plus a manifest of model versions and scan settings. This is not generative deblurring and cannot recover detail absent from the source; test on real gate footage before relying on it.
- ANPR uses the existing MIT FastALPR / YOLOv9 plate detector / fast-plate-ocr stack, with the project's Indian-plate fine-tuned OCR model retained as the default. No new model weights or accuracy claims are included in this release.

## Validation

The release checks include Firebase account provisioning/authorization, disabled-account handling, password-reset routing, OCR image enhancement, and the existing API/pipeline tests. GitHub Actions also builds the Windows setup file and verifies installation, startup, and uninstall on Windows.
