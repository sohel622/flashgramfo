package com.flashgram.app;

import android.Manifest;
import android.content.ContentResolver;
import android.content.ContentUris;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.provider.MediaStore;
import android.util.Base64;
import android.util.Size;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.PermissionState;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.getcapacitor.annotation.Permission;
import com.getcapacitor.annotation.PermissionCallback;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.Locale;

/** Native device media gallery (Photos and videos) + Camera/Audio permissions bridge. */
@CapacitorPlugin(
        name = "RFMedia",
        permissions = {
                @Permission(
                        alias = "photosAndVideos",
                        strings = {
                                Manifest.permission.READ_MEDIA_IMAGES,
                                Manifest.permission.READ_MEDIA_VIDEO
                        }
                ),
                @Permission(
                        alias = "legacyStorage",
                        strings = { Manifest.permission.READ_EXTERNAL_STORAGE }
                ),
                @Permission(
                        alias = "cameraAudio",
                        strings = {
                                Manifest.permission.CAMERA,
                                Manifest.permission.RECORD_AUDIO
                        }
                )
        }
)
public class RFMediaPlugin extends Plugin {

    private String mediaAlias() {
        return Build.VERSION.SDK_INT >= 33 ? "photosAndVideos" : "legacyStorage";
    }

    @PluginMethod
    public void requestCameraPermission(PluginCall call) {
        if (getPermissionState("cameraAudio") == PermissionState.GRANTED) {
            JSObject ret = new JSObject();
            ret.put("granted", true);
            call.resolve(ret);
            return;
        }
        requestPermissionForAlias("cameraAudio", call, "onCameraPermissionResult");
    }

    @PermissionCallback
    private void onCameraPermissionResult(PluginCall call) {
        JSObject ret = new JSObject();
        ret.put("granted", getPermissionState("cameraAudio") == PermissionState.GRANTED);
        call.resolve(ret);
    }

    @PluginMethod
    public void requestMediaPermission(PluginCall call) {
        String alias = mediaAlias();
        if (getPermissionState(alias) == PermissionState.GRANTED) {
            JSObject ret = new JSObject();
            ret.put("granted", true);
            call.resolve(ret);
            return;
        }
        requestPermissionForAlias(alias, call, "onMediaPermissionResult");
    }

    @PermissionCallback
    private void onMediaPermissionResult(PluginCall call) {
        JSObject ret = new JSObject();
        ret.put("granted", getPermissionState(mediaAlias()) == PermissionState.GRANTED);
        call.resolve(ret);
    }

    @PluginMethod
    public void getRecentMedia(PluginCall call) {
        JSObject ret = new JSObject();
        JSArray items = new JSArray();
        boolean granted = getPermissionState(mediaAlias()) == PermissionState.GRANTED;
        ret.put("granted", granted);
        if (!granted) {
            ret.put("items", items);
            call.resolve(ret);
            return;
        }

        int limit = call.getInt("limit", 48);
        if (limit < 1) limit = 24;
        if (limit > 100) limit = 100;

        ContentResolver resolver = getContext().getContentResolver();
        Uri collection = MediaStore.Files.getContentUri("external");
        String[] projection = new String[] {
                MediaStore.Files.FileColumns._ID,
                MediaStore.Files.FileColumns.MEDIA_TYPE,
                MediaStore.Files.FileColumns.MIME_TYPE,
                MediaStore.Files.FileColumns.DISPLAY_NAME,
                MediaStore.Files.FileColumns.DATE_ADDED,
                MediaStore.Video.VideoColumns.DURATION
        };
        String selection = MediaStore.Files.FileColumns.MEDIA_TYPE + "=? OR " + MediaStore.Files.FileColumns.MEDIA_TYPE + "=?";
        String[] selectionArgs = new String[] {
                String.valueOf(MediaStore.Files.FileColumns.MEDIA_TYPE_IMAGE),
                String.valueOf(MediaStore.Files.FileColumns.MEDIA_TYPE_VIDEO)
        };
        String sortOrder = MediaStore.Files.FileColumns.DATE_ADDED + " DESC";

        try (Cursor cursor = resolver.query(collection, projection, selection, selectionArgs, sortOrder)) {
            if (cursor != null) {
                int idCol = cursor.getColumnIndexOrThrow(MediaStore.Files.FileColumns._ID);
                int typeCol = cursor.getColumnIndexOrThrow(MediaStore.Files.FileColumns.MEDIA_TYPE);
                int mimeCol = cursor.getColumnIndex(MediaStore.Files.FileColumns.MIME_TYPE);
                int nameCol = cursor.getColumnIndex(MediaStore.Files.FileColumns.DISPLAY_NAME);
                int durCol = cursor.getColumnIndex(MediaStore.Video.VideoColumns.DURATION);

                int count = 0;
                while (cursor.moveToNext() && count < limit) {
                    long id = cursor.getLong(idCol);
                    int mediaType = cursor.getInt(typeCol);
                    boolean isVideo = mediaType == MediaStore.Files.FileColumns.MEDIA_TYPE_VIDEO;
                    Uri itemUri = ContentUris.withAppendedId(
                            isVideo ? MediaStore.Video.Media.EXTERNAL_CONTENT_URI : MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                            id
                    );
                    String mime = mimeCol >= 0 ? cursor.getString(mimeCol) : (isVideo ? "video/mp4" : "image/jpeg");
                    String name = nameCol >= 0 ? cursor.getString(nameCol) : (isVideo ? "video.mp4" : "photo.jpg");
                    long durMs = (isVideo && durCol >= 0) ? cursor.getLong(durCol) : 0L;

                    String thumbDataUrl = makeThumbDataUrl(resolver, itemUri, id, isVideo);
                    JSObject row = new JSObject();
                    row.put("id", String.valueOf(id));
                    row.put("uri", itemUri.toString());
                    row.put("name", name != null ? name : (isVideo ? "video.mp4" : "photo.jpg"));
                    row.put("mimeType", mime != null ? mime : (isVideo ? "video/mp4" : "image/jpeg"));
                    row.put("isVideo", isVideo);
                    row.put("durationMs", durMs);
                    if (thumbDataUrl != null) row.put("thumbDataUrl", thumbDataUrl);
                    items.put(row);
                    count++;
                }
            }
        } catch (Throwable ignored) {
        }

        ret.put("items", items);
        call.resolve(ret);
    }

    private String makeThumbDataUrl(ContentResolver resolver, Uri itemUri, long id, boolean isVideo) {
        Bitmap bmp = null;
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                bmp = resolver.loadThumbnail(itemUri, new Size(220, 220), null);
            } else if (isVideo) {
                bmp = MediaStore.Video.Thumbnails.getThumbnail(resolver, id, MediaStore.Video.Thumbnails.MINI_KIND, null);
            } else {
                bmp = MediaStore.Images.Thumbnails.getThumbnail(resolver, id, MediaStore.Images.Thumbnails.MINI_KIND, null);
            }
            if (bmp == null) return null;
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            bmp.compress(Bitmap.CompressFormat.JPEG, 72, out);
            byte[] bytes = out.toByteArray();
            if (bytes.length == 0) return null;
            return "data:image/jpeg;base64," + Base64.encodeToString(bytes, Base64.NO_WRAP);
        } catch (Throwable ignored) {
            return null;
        } finally {
            if (bmp != null && !bmp.isRecycled()) {
                try { bmp.recycle(); } catch (Throwable ignored) {}
            }
        }
    }

    @PluginMethod
    public void copyUriToCache(PluginCall call) {
        String uriStr = call.getString("uri");
        String fileName = call.getString("name");
        if (uriStr == null || uriStr.isEmpty()) {
            call.reject("Missing media uri");
            return;
        }
        try {
            Uri uri = Uri.parse(uriStr);
            String cleanName = (fileName != null && !fileName.isEmpty())
                    ? fileName.replaceAll("[^a-zA-Z0-9._-]", "_")
                    : String.format(Locale.US, "rf_pick_%d.bin", System.currentTimeMillis());
            File outDir = new File(getContext().getCacheDir(), "rf-picked");
            if (!outDir.exists()) outDir.mkdirs();
            File outFile = new File(outDir, System.currentTimeMillis() + "_" + cleanName);
            try (InputStream in = getContext().getContentResolver().openInputStream(uri);
                 FileOutputStream out = new FileOutputStream(outFile)) {
                if (in == null) {
                    call.reject("Unable to open selected file");
                    return;
                }
                byte[] buf = new byte[32 * 1024];
                int n;
                while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            }
            JSObject ret = new JSObject();
            ret.put("path", outFile.getAbsolutePath());
            call.resolve(ret);
        } catch (Throwable e) {
            call.reject("Failed to read selected file: " + e.getMessage());
        }
    }
}
