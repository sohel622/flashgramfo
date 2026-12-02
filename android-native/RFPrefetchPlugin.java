package com.flashgram.app;

import android.content.Context;

import androidx.work.Constraints;
import androidx.work.Data;
import androidx.work.ExistingPeriodicWorkPolicy;
import androidx.work.ExistingWorkPolicy;
import androidx.work.NetworkType;
import androidx.work.OneTimeWorkRequest;
import androidx.work.PeriodicWorkRequest;
import androidx.work.WorkManager;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.concurrent.TimeUnit;

/** Bridge between index.html and the background video saver. */
@CapacitorPlugin(name = "RFPrefetch")
public class RFPrefetchPlugin extends Plugin {

    static Constraints constraints() {
        // Mobile data is allowed (Sohel's choice); skip when the battery is low.
        return new Constraints.Builder()
                .setRequiredNetworkType(NetworkType.CONNECTED)
                .setRequiresBatteryNotLow(true)
                .build();
    }

    /** Every ~15 minutes, even when the app is closed. Called on every app start. */
    static void schedulePeriodic(Context c) {
        try {
            PeriodicWorkRequest req = new PeriodicWorkRequest.Builder(RFPrefetchWorker.class, 15, TimeUnit.MINUTES)
                    .setConstraints(constraints())
                    .build();
            WorkManager.getInstance(c).enqueueUniquePeriodicWork("rf-prefetch-periodic", ExistingPeriodicWorkPolicy.KEEP, req);
            OneTimeWorkRequest now = new OneTimeWorkRequest.Builder(RFPrefetchWorker.class)
                    .setConstraints(constraints())
                    .build();
            WorkManager.getInstance(c).enqueueUniqueWork("rf-prefetch-open", ExistingWorkPolicy.KEEP, now);
        } catch (Throwable ignored) {
        }
    }

    @PluginMethod
    public void getIndex(PluginCall call) {
        JSObject ret = new JSObject();
        JSArray items = new JSArray();
        try {
            Context c = getContext();
            File d = RFPrefetchWorker.dir(c);
            JSONObject index = RFPrefetchWorker.readIndex(c);
            JSONObject map = index.optJSONObject("items");
            if (map != null) {
                Iterator<String> it = map.keys();
                while (it.hasNext()) {
                    String url = it.next();
                    File f = new File(d, map.optString(url, ""));
                    if (f.isFile() && f.length() > 0) {
                        JSObject o = new JSObject();
                        o.put("url", url);
                        o.put("path", f.getAbsolutePath());
                        items.put(o);
                    }
                }
            }
            File posts = new File(d, "posts.json");
            if (posts.isFile()) {
                try (InputStream in = new FileInputStream(posts)) {
                    ret.put("posts", new String(RFPrefetchWorker.readAll(in, 8L * 1024 * 1024), StandardCharsets.UTF_8));
                    ret.put("postsAt", posts.lastModified());
                }
            }
        } catch (Throwable ignored) {
        }
        ret.put("items", items);
        call.resolve(ret);
    }

    @PluginMethod
    public void kick(PluginCall call) {
        try {
            Context c = getContext();
            String rendition = call.getString("rendition");
            if (rendition != null && rendition.matches("[a-z0-9_,]{3,60}")) {
                c.getSharedPreferences(RFPrefetchWorker.PREFS, Context.MODE_PRIVATE).edit().putString("rendition", rendition).apply();
            }
            List<String> urls = new ArrayList<>();
            JSArray arr = call.getArray("urls");
            if (arr != null) {
                for (int i = 0; i < arr.length() && urls.size() < RFPrefetchWorker.MAX_VIDEOS; i++) {
                    String u = arr.optString(i, "");
                    if (u.startsWith("https://")) urls.add(u);
                }
            }
            if (!urls.isEmpty()) {
                Data input = new Data.Builder().putStringArray("urls", urls.toArray(new String[0])).build();
                OneTimeWorkRequest req = new OneTimeWorkRequest.Builder(RFPrefetchWorker.class)
                        .setConstraints(constraints())
                        .setInputData(input)
                        .build();
                WorkManager.getInstance(c).enqueueUniqueWork("rf-prefetch-next", ExistingWorkPolicy.REPLACE, req);
            }
        } catch (Throwable ignored) {
        }
        call.resolve();
    }
}
