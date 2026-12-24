// Compile against Lumi Pro DJ Link Simulator 0.4.1-dev-5. Keep its packet sender,
// deck controls and clocks, substituting an in-memory library for USB hardware.
package co.victorblan.tech.lumi.prolink.simulator;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;

public final class CubeDecks {
    static UsbLibrary.Track track(JsonNode item) {
        int bpm = item.required("bpm").asInt();
        int duration = item.required("duration").asInt();
        int offset = item.required("downbeat").asInt();
        if (bpm < 1 || bpm > 400 || duration < 1 || duration > 3_600_000 || offset < 0)
            throw new IllegalArgumentException("Invalid timing in test fixture");
        var beats = new ArrayList<UsbLibrary.BeatPoint>();
        for (int i = 0; ; i++) {
            long time = offset + Math.round(i * 60_000.0 / bpm);
            if (time >= duration) break;
            beats.add(new UsbLibrary.BeatPoint(i + 1, i % 4 + 1, bpm * 100, time));
        }
        return new UsbLibrary.Track(item.required("id").asInt(), item.required("title").asText(),
                item.required("artist").asText(), bpm * 100, duration, Path.of("local"), true, beats);
    }

    public static void main(String[] args) throws Exception {
        var tracks = new ArrayList<UsbLibrary.Track>();
        var items = new ObjectMapper().readTree(Path.of("tracks.json").toFile());
        items.forEach(item -> tracks.add(track(item)));
        var library = UsbLibrary.forTesting(Path.of("Cube Dance"), tracks,
                List.of(new UsbLibrary.Playlist(1, "Test set", tracks)));
        var one = new PlayerState(1);
        var two = new PlayerState(2);
        one.configureUsb(library);
        one.load(tracks.get(0));
        two.loadFrom(one.usb(), tracks.get(1).id());
        one.setOnAir(true);
        one.setMaster(true);
        two.setOnAir(false);
        two.setMaster(false);
        one.play();
        var players = List.of(one, two);
        String token = System.getenv("LUMI_SIM_TOKEN");
        if (token == null || token.length() < 16) throw new IllegalArgumentException("Missing control token");
        var endpoint = ProLinkBroadcaster.selectEndpoint(null);
        if (args.length != 1 || !endpoint.localAddressText().equals(args[0])) {
            throw new IllegalStateException("Expected the private VM address on the simulator interface");
        }
        try (var mix = new AutoMixController(players, library);
             var faults = new TrafficFaultController(players, mix);
             var sender = new ProLinkBroadcaster(players, endpoint.interfaceName(),
                     ProLinkTrafficProfile.CDJ_1500X, faults);
             var controls = new RemoteControlServer(library, players, mix, sender, faults,
                     endpoint.localAddressText(), 17840, token)) {
            sender.start();
            controls.start();
            System.out.println("Lumi sending two players from " + endpoint.localAddressText());
            new CountDownLatch(1).await();
        }
    }
}
