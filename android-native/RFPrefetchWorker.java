package com.flashgram.app;

import android.content.Context;
import android.content.SharedPreferences;

import androidx.annotation.NonNull;
import androidx.work.Worker;
import androidx.work.WorkerParameters;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Background video saver for ReelFlow.
 *
 * Runs through Android WorkManager, so it keeps working after the app is
 * closed or swiped away (about every 15 minutes, which is the shortest
 * interval Android allows, plus once whenever the app asks for it).
 *
 * - With "urls" input (sent by the app): saves exactly those videos.
 * - Without input (periodic run): reads the newest posts from Supabase
 *   (public read with the app's own public key), saves that list to
 *   posts.json and downloads the first 5 videos.
 *
 * Files live in files/prefetch/. Total size is capped at 150 MB; the
 * oldest files are removed first. Nothing is ever written to the server.
 */
public class RFPrefetchWorker extends Worker {
    static final String PREFS = "rf_prefetch";
    static final int MAX_VIDEOS = 5;
    static final int MAX_FILES = 20;
    static final long MAX_BYTES = 150L * 1024 * 1024;
    static final long MAX_FILE_BYTES = 60L * 1024 * 1024;

    public RFPrefetchWorker(@NonNull Context context, @NonNull WorkerParameters params) {
        super(context, params);
    }

    static File dir(Context c) {
        File d = new File(c.getFilesDir(), "prefetch");
        if (!d.exists()) d.mkdirs();
        return d;
    }

    @NonNull
    @Override
    public Result doWork() {
        Context c = getApplicationContext();
        try {
            SharedPreferences sp = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
            String rendition = sp.getString("rendition", "w_360,q_auto,f_mp4");
            List<String> urls = new ArrayList<>();
            String[] given = getInputData().getStringArray("urls");
            if (given != null) {
                for (String u : given) {
                    if (u != null && u.startsWith("https://") && !urls.contains(u)) urls.add(u);
                }
            }
            boolean networkFailed = false;
            if (urls.isEmpty()) {
                String[] cfg = readConfig(c, sp);
                if (cfg == null) return Result.success();
                String body = httpGetString(cfg[0] + "/rest/v1/posts?select=*&order=created_at.desc&limit=30", cfg[1]);
                if (body == null) {
                    networkFailed = true;
                } else {
                    JSONArray arr = new JSONArray(body);
                    writeAtomic(new File(dir(c), "posts.json"), body.getBytes(StandardCharsets.UTF_8));
                    for (int i = 0; i < arr.length() && urls.size() < MAX_VIDEOS; i++) {
                        JSONObject o = arr.optJSONObject(i);
                        if (o == null) continue;
                        String v = o.optString("video_url", "");
                        if (v.isEmpty()) continue;
                        String p = playable(v, rendition);
                        if (p.startsWith("https://") && !urls.contains(p)) urls.add(p);
                    }
                }
            }

            JSONObject index = readIndex(c);
            JSONObject items = index.optJSONObject("items");
            if (items == null) items = new JSONObject();
            Set<String> keep = new HashSet<>();
            for (String u : urls) {
                if (isStopped()) break;
                String name = sha1(u) + ".mp4";
                File f = new File(dir(c), name);
                if (!f.exists() || f.length() == 0) {
                    if (!download(u, f)) { networkFailed = true; continue; }
                }
                f.setLastModified(System.currentTimeMillis());
                items.put(u, name);
                keep.add(name);
            }

            prune(c, items, keep);
            index.put("items", items);
            index.put("updatedAt", System.currentTimeMillis());
            writeAtomic(new File(dir(c), "index.json"), index.toString().getBytes(StandardCharsets.UTF_8));
            return networkFailed && keep.isEmpty() ? Result.retry() : Result.success();
        } catch (Throwable t) {
            return Result.retry();
        }
    }

    /** Same rule as playableVideoUrl() in index.html. */
    static String playable(String url, String rendition) {
        if (url.startsWith("http://res.cloudinary.com/")) url = "https://" + url.substring(7);
        if (url.contains("res.cloudinary.com") && url.contains("/video/upload/")) {
            if (url.contains("f_mp4") || url.contains("f_auto") || url.contains("w_360") || url.contains("w_720")) return url;
            return url.replace("/video/upload/", "/video/upload/" + rendition + "/");
        }
        return url;
    }

    /** Supabase URL + public key, read once from the app's own index.html. */
    static String[] readConfig(Context c, SharedPreferences sp) {
        String u = sp.getString("sb_url", null);
        String k = sp.getString("sb_key", null);
        if (u != null && k != null) return new String[]{u, k};
        try (InputStream in = c.getAssets().open("public/index.html")) {
            String html = new String(readAll(in, 4L * 1024 * 1024), StandardCharsets.UTF_8);
            Matcher mu = Pattern.compile("url:\\s*'(https://[a-z0-9]+\\.supabase\\.co)'").matcher(html);
            Matcher mk = Pattern.compile("anonKey:\\s*'([A-Za-z0-9._-]+)'").matcher(html);
            if (mu.find() && mk.find()) {
                u = mu.group(1);
                k = mk.group(1);
                sp.edit().putString("sb_url", u).putString("sb_key", k).apply();
                return new String[]{u, k};
            }
        } catch (Exception ignored) {
        }
        return null;
    }

    static JSONObject readIndex(Context c) {
        File f = new File(dir(c), "index.json");
        if (!f.exists()) return new JSONObject();
        try (InputStream in = new java.io.FileInputStream(f)) {
            return new JSONObject(new String(readAll(in, 2L * 1024 * 1024), StandardCharsets.UTF_8));
        } catch (Exception e) {
            return new JSONObject();
        }
    }

    /** Drop entries whose file is gone; keep at most MAX_FILES / MAX_BYTES, oldest removed first. */
    static void prune(Context c, JSONObject items, Set<String> keep) {
        File[] files = dir(c).listFiles((d, n) -> n.endsWith(".mp4") || n.endsWith(".part"));
        if (files != null) {
            long now = System.currentTimeMillis();
            for (File f : files) {
                if (f.getName().endsWith(".part") && now - f.lastModified() > 6L * 60 * 60 * 1000) f.delete();
            }
            files = dir(c).listFiles((d, n) -> n.endsWith(".mp4"));
        }
        if (files != null) {
            Arrays.sort(files, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
            long total = 0;
            int count = 0;
            for (File f : files) {
                boolean must = keep.contains(f.getName());
                if (!must && (count >= MAX_FILES || total + f.length() > MAX_BYTES)) {
                    f.delete();
                    continue;
                }
                total += f.length();
                count++;
            }
        }
        List<String> dead = new ArrayList<>();
        Iterator<String> it = items.keys();
        while (it.hasNext()) {
            String key = it.next();
            String name = items.optString(key, "");
            if (name.isEmpty() || !new File(dir(c), name).exists()) dead.add(key);
        }
        for (String key : dead) items.remove(key);
    }

    static String httpGetString(String url, String key) {
        HttpURLConnection con = null;
        try {
            con = (HttpURLConnection) new URL(url).openConnection();
            con.setConnectTimeout(15000);
            con.setReadTimeout(30000);
            con.setRequestProperty("apikey", key);
            con.setRequestProperty("Authorization", "Bearer " + key);
            con.setRequestProperty("Accept", "application/json");
            if (con.getResponseCode() != 200) return null;
            try (InputStream in = con.getInputStream()) {
                return new String(readAll(in, 8L * 1024 * 1024), StandardCharsets.UTF_8);
            }
        } catch (Exception e) {
            return null;
        } finally {
            if (con != null) con.disconnect();
        }
    }

    static boolean download(String url, File dest) {
        File tmp = new File(dest.getParentFile(), dest.getName() + ".part");
        HttpURLConnection con = null;
        try {
            con = (HttpURLConnection) new URL(url).openConnection();
            con.setConnectTimeout(15000);
            con.setReadTimeout(60000);
            con.setInstanceFollowRedirects(true);
            if (con.getResponseCode() != 200) return false;
            long len = con.getContentLengthLong();
            if (len > MAX_FILE_BYTES) return false;
            long written = 0;
            try (InputStream in = con.getInputStream(); OutputStream out = new FileOutputStream(tmp)) {
                byte[] buf = new byte[64 * 1024];
                int n;
                while ((n = in.read(buf)) > 0) {
                    written += n;
                    if (written > MAX_FILE_BYTES) throw new Exception("too big");
                    out.write(buf, 0, n);
                }
            }
            if (written == 0 || (len > 0 && written != len)) { tmp.delete(); return false; }
            if (dest.exists()) dest.delete();
            return tmp.renameTo(dest);
        } catch (Exception e) {
            tmp.delete();
            return false;
        } finally {
            if (con != null) con.disconnect();
        }
    }

    static void writeAtomic(File f, byte[] data) throws Exception {
        File tmp = new File(f.getParentFile(), f.getName() + ".tmp");
        try (OutputStream out = new FileOutputStream(tmp)) {
            out.write(data);
        }
        if (!tmp.renameTo(f)) {
            f.delete();
            if (!tmp.renameTo(f)) throw new Exception("rename failed");
        }
    }

    static byte[] readAll(InputStream in, long max) throws Exception {
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] buf = new byte[32 * 1024];
        int n;
        long total = 0;
        while ((n = in.read(buf)) > 0) {
            total += n;
            if (total > max) throw new Exception("too big");
            bos.write(buf, 0, n);
        }
        return bos.toByteArray();
    }

    static String sha1(String s) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-1");
        byte[] h = md.digest(s.getBytes(StandardCharsets.UTF_8));
        StringBuilder sb = new StringBuilder();
        for (byte b : h) sb.append(String.format("%02x", b));
        return sb.toString();
    }
}
