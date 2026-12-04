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
cp android-native/MainActivity.java android-native/RFPrefetchPlugin.java android-native/RFPrefetchWorker.java android-native/RFMediaPlugin.java "$J/"
echo "background video saver and media plugin sources copied"

if [ -d android-native/res ]; then
  R=android/app/src/main/res
  mkdir -p "$R/xml" "$R/values" "$R/drawable"
  cp -f android-native/res/xml/*.xml "$R/xml/"
  cp -f android-native/res/values/*.xml "$R/values/"
  cp -f android-native/res/drawable/*.xml "$R/drawable/"
  echo "android app shortcut resources copied"
fi

python3 - <<'PY'
import pathlib, re

manifest = pathlib.Path('android/app/src/main/AndroidManifest.xml')
if manifest.exists():
    ms = manifest.read_text()
    m = re.search(r'<activity\b[^>]*android:name="\.MainActivity"[^>]*>', ms)
    if not m:
        raise SystemExit('ERROR: .MainActivity not found in AndroidManifest.xml')
    tag = m.group(0)
    if 'android:launchMode=' not in tag:
        new_tag = tag[:-1] + ' android:launchMode="singleTask">'
        ms = ms[:m.start()] + new_tag + ms[m.end():]
        print('MainActivity launchMode="singleTask" ensured')
    if 'android.app.shortcuts' not in ms:
        m2 = re.search(r'(<activity\b[^>]*android:name="\.MainActivity"[^>]*>.*?</activity>)', ms, re.S)
        if not m2:
            raise SystemExit('ERROR: closing </activity> for .MainActivity not found')
        meta = '        <meta-data\n            android:name="android.app.shortcuts"\n            android:resource="@xml/shortcuts" />\n'
        body = m2.group(1).replace('</activity>', meta + '    </activity>', 1)
        ms = ms[:m2.start()] + body + ms[m2.end():]
        print('android.app.shortcuts meta-data added to MainActivity')
    else:
        print('android.app.shortcuts meta-data already present')
    manifest.write_text(ms)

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
