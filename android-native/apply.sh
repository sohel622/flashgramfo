#!/usr/bin/env bash
# Run by .github/workflows/build-apk.yml after "Install and Setup Capacitor".
# 1) Puts the Supabase library inside the APK (no internet needed to start).
# 2) Adds the background video saver (RFPrefetch) to the Android app.
set -euo pipefail

if [ -f vendor/supabase.js ]; then
  mkdir -p dist/vendor
  cp vendor/supabase.js dist/vendor/supabase.js
  npx cap copy android
  test -f android/app/src/main/assets/public/vendor/supabase.js
  echo "bundled supabase.js copied into the APK"
fi

J=android/app/src/main/java/com/flashgram/app
mkdir -p "$J"
cp android-native/MainActivity.java android-native/RFPrefetchPlugin.java android-native/RFPrefetchWorker.java "$J/"
echo "background video saver sources copied"

python3 - <<'PY'
import pathlib, re
p = pathlib.Path('android/app/build.gradle')
s = p.read_text()
if 'androidx.work:work-runtime' in s:
    print('work-runtime already present')
else:
    s2, n = re.subn(r'(\ndependencies\s*\{\n)', r'\1    implementation "androidx.work:work-runtime:2.9.1"\n', s, count=1)
    if n != 1:
        raise SystemExit('ERROR: dependencies block not found in android/app/build.gradle')
    p.write_text(s2)
    print('work-runtime 2.9.1 added')
PY
