package com.flashgram.app;

import android.os.Bundle;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        // Background video saver (see RFPrefetchPlugin / RFPrefetchWorker).
        registerPlugin(RFPrefetchPlugin.class);
        super.onCreate(savedInstanceState);
        RFPrefetchPlugin.schedulePeriodic(getApplicationContext());
    }
}
