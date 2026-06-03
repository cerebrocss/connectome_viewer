#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$APP_DIR"
APP_NAME="Neurite"
ENTRY="$APP_DIR/connectome_viewer.py"
ICON="$APP_DIR/assets/app.icns"

cd "$PROJECT_ROOT"

python -m pip install \
  numpy \
  matplotlib \
  pandas \
  PyQt5 \
  pynrrd \
  pyinstaller \
  requests \
  vispy

ICON_ARGS=()
if [[ -f "$ICON" ]]; then
  ICON_ARGS=(--icon "$ICON")
else
  echo "No app.icns found at $ICON. Building without a custom icon."
fi

python -m PyInstaller \
  --noconfirm \
  --clean \
  --windowed \
  --name "$APP_NAME" \
  --paths "$PROJECT_ROOT/src" \
  --collect-data vispy \
  --hidden-import vispy.app.backends._pyqt5 \
  --exclude-module IPython \
  --exclude-module ipykernel \
  --exclude-module ipywidgets \
  --exclude-module jupyter \
  --exclude-module jupyter_client \
  --exclude-module jupyter_core \
  --exclude-module jupyterlab \
  --exclude-module nbformat \
  --exclude-module notebook \
  --exclude-module plotly \
  --exclude-module scipy \
  --exclude-module seaborn \
  --exclude-module sklearn \
  --exclude-module tensorboard \
  --exclude-module tensorflow \
  --exclude-module torch \
  --distpath "$APP_DIR/dist" \
  --workpath "$APP_DIR/build" \
  --specpath "$APP_DIR" \
  --add-data "$APP_DIR/assets/app.icns:assets" \
  --add-data "$APP_DIR/assets/splash.png:assets" \
  "${ICON_ARGS[@]}" \
  "$ENTRY"

hdiutil create \
  -volname "$APP_NAME" \
  -srcfolder "$APP_DIR/dist/$APP_NAME.app" \
  -ov \
  -format UDZO \
  "$APP_DIR/dist/$APP_NAME.dmg"

echo "Built:"
echo "  $APP_DIR/dist/$APP_NAME.app"
echo "  $APP_DIR/dist/$APP_NAME.dmg"
