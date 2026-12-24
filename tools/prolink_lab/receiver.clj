;; Headless Beat Link Trigger receiver. Only the explicit VM rehearsal can
;; supplement Lumi's network transport with host rekordbox analysis.
(require '[beat-link-trigger.overlay :as overlay]
         '[cheshire.core :as json]
         '[org.httpkit.server :as http])
(import '[org.deepsymmetry.beatlink BeatFinder BeatListener PrecisePositionListener
          DeviceFinder VirtualCdj CdjStatus MixerStatus Util]
        '[org.deepsymmetry.beatlink.data CrateDigger BeatGridFinder WaveformDetailComponent
          WaveformPreviewComponent AnalysisTagFinder AnalysisTagListener DeckReference]
        '[org.deepsymmetry.cratedigger.pdb RekordboxAnlz$SongStructureTag]
        '[java.awt.image BufferedImage]
        '[java.io ByteArrayInputStream ByteArrayOutputStream]
        '[javax.imageio ImageIO])

(defn song-structure [tag grid]
  ;; These are rekordbox's own phrase labels and original track times.
  (when (instance? RekordboxAnlz$SongStructureTag tag)
    (try
      (let [body (.body tag)]
        {:mood (some-> body .mood .name)
         :phrases (vec (for [entry (.entries body)
                             :let [beat (int (.beat entry))]
                             :when (and grid (<= 1 beat (.-beatCount grid)))]
                         {:label (Util/phraseLabel entry) :beat beat
                          :ms (.getTimeWithinTrack grid beat)}))})
      (catch Exception e (println "Phrase data unavailable:" (.getMessage e)) nil))))

(def guest (first *command-line-args*))
(def rehearsal
  (when (and guest (= "--rekordbox" (second *command-line-args*)))
    (load-file (str (.getParent (java.io.File. *file*)) "/rehearsal.clj"))))

(defn rehearsal-data [status]
  (when (and rehearsal (.startsWith (.getDeviceName status) "LUMI-SIM-"))
    (get rehearsal (.getRekordboxId status))))
(def finder (DeviceFinder/getInstance))
(def cdj (VirtualCdj/getInstance))
(def beats (BeatFinder/getInstance))
(def events (atom {}))
(def ready (atom false))
(def analysis (AnalysisTagFinder/getInstance))
(def structures (atom {}))

(defn accepted? [event]
  (or (nil? guest) (= guest (.getHostAddress (.getAddress event)))))

(defn age-ms [event]
  (quot (- (System/nanoTime) (.getTimestamp event)) 1000000))

(defn fresh? [event]
  (and event (< (age-ms event) 2000)))

(defn matches? [status ref]
  (and ref (= (.getTrackSourcePlayer status) (.-player ref))
       (= (.getTrackSourceSlot status) (.-slot ref))
       (= (.getRekordboxId status) (.-rekordboxId ref))))

(defn player-structure [n status]
  ;; Read only Beat Link's hot cache. Both sources must follow the current load.
  (when (.isRunning analysis)
    (let [deck (DeckReference/getDeckReference (int n) 0)
          entry (get-in (.getLoadedAnalysisTags analysis) [deck "PSSI.EXT"])
          grid (.getLatestBeatGridFor (BeatGridFinder/getInstance) (int n))
          cached (get @structures n)]
      (when (and entry (matches? status (.-dataReference entry)))
        (let [grid (when (and grid (matches? status (.-dataReference grid))) grid)]
          (if (and (identical? entry (:entry cached)) (identical? grid (:grid cached)))
            (:data cached)
            (let [data (song-structure (some-> entry .-taggedSection .body) grid)]
              (swap! structures assoc n {:entry entry :grid grid :data data})
              data)))))))

(defn device-info [device]
  (let [n (.getDeviceNumber device)
        status (.getLatestStatusFor cdj (int n))
        {:keys [position positions beat beat-count]} (get @events n)]
    (when (and (accepted? device) (fresh? status) (= (.getAddress device) (.getAddress status)))
      (cond
        (instance? MixerStatus status)
        [[:mixers n] (overlay/describe-status n)]

        (instance? CdjStatus status)
        (let [id (.getRekordboxId status)
              metadata (.getLatestMetadataFor overlay/metadata-finder (int n))
              track (when (and metadata (matches? status (.-trackReference metadata)))
                      (merge (overlay/format-metadata n) (player-structure n status)))]
          [[:players n]
           (merge (overlay/describe-status n)
                  {:number n :name (.getDeviceName device)
                   :address (.getHostAddress (.getAddress device))
                   :track (or (:track (rehearsal-data status)) (assoc track :id id))
                   :source-slot (str (.getTrackSourceSlot status))
                   :position-packets positions :beat-packets beat-count}
                  (when (and (.isPlaying status) (fresh? beat)
                             (> (.getTimestamp beat) (.getTimestamp status))
                             (.isBeatWithinBarMeaningful beat))
                    {:beat-within-bar (.getBeatWithinBar beat)})
                  (if (and (fresh? position) (= (.getAddress position) (.getAddress device)))
                    {:position-age-ms (age-ms position)
                     :time-played (overlay/format-time (.getPlaybackPosition position))
                     :time-remaining (overlay/format-time (max 0 (- (.getTrackLength position)
                                                                    (.getPlaybackPosition position))))}
                    (overlay/describe-times n)))])))))

(defn params []
  (let [data (if (and @ready (.isRunning cdj))
               (reduce (fn [m [keys info]] (assoc-in m keys info))
                       {:players {}} (keep device-info (.getCurrentDevices finder)))
               {:players {}})]
    {:status 200 :headers {"Content-Type" "application/json" "Cache-Control" "no-store"}
     :body (json/encode data)}))

(defn render-view [view n ms playing]
  (let [image (BufferedImage. 408 56 BufferedImage/TYPE_INT_ARGB)
        g (.createGraphics image)
        out (ByteArrayOutputStream.)]
    (.setBounds view 0 0 408 56)
    (.setPlaybackState view (int n) (long ms) (boolean playing))
    (try (.paint view g) (finally (.dispose g)))
    (ImageIO/write image "png" out)
    {:status 200 :headers {"Content-Type" "image/png" "Cache-Control" "no-store"}
     :body (ByteArrayInputStream. (.toByteArray out))}))

(defn render-detail [detail cues grid n ms playing]
  ;; Use Beat Link's interpolated time between position packets.
  (let [view (WaveformDetailComponent. detail ^org.deepsymmetry.beatlink.data.CueList cues grid)]
    (.setScale view 1)
    (render-view view n ms playing)))

(defn rehearsal-wave [data status n zoom]
  (let [{:keys [detail preview grid cues]} data
        position (get-in @events [n :position])
        playing (.isPlaying status)]
    (when (and (fresh? position) (accepted? position))
      (let [rate (org.deepsymmetry.beatlink.Util/pitchToMultiplier (.getPitch status))
            ms (+ (.getPlaybackPosition position) (if playing (* rate (age-ms position)) 0))]
        (if zoom
          (render-detail detail cues grid n ms playing)
          (render-view (WaveformPreviewComponent. preview (int (/ (.getTotalTime detail) 1000)) cues)
                       n ms playing))))))

(defn wave [mode player]
  ;; Never enter BLT's offline sample renderer, even during discovery.
  (when (and @ready (.isRunning cdj) (.isRunning overlay/metadata-finder))
    (let [n (Integer/parseInt player)
          status (.getLatestStatusFor cdj (int n))
          detail (= mode "detail")
          waveform (if detail (.getLatestDetailFor overlay/waveform-finder (int n))
                              (.getLatestPreviewFor overlay/waveform-finder (int n)))]
      (when (and (instance? CdjStatus status) (accepted? status) (fresh? status) (.isTrackLoaded status))
        (if-let [data (rehearsal-data status)]
          (rehearsal-wave data status n detail)
          (when (and waveform (matches? status (.-dataReference waveform)))
            (if detail
              (let [ms (.getTimeFor overlay/time-finder (int n))
                    track (.getLatestMetadataFor overlay/metadata-finder (int n))
                    grid (.getLatestBeatGridFor (BeatGridFinder/getInstance) (int n))]
                (when-not (neg? ms)
                  (render-detail waveform (some-> track .getCueList) grid n ms (.isPlaying status))))
              (overlay/return-wave-preview player "408" "56"))))))))

(defn handler [request]
  (let [path (:uri request)]
    (if (= "/params.json" path)
      (params)
      (or (when-let [[_ mode n] (re-matches #"/wave-(preview|detail)/([1-9]|1[0-5])" path)]
            (wave mode n))
          {:status 404 :body ""}))))

(defn connect []
  ;; Beat Link picks an unused number. Crate Digger can read exported
  ;; rekordbox analysis over the player network even without a slot in 1-4.
  (when (.start cdj)
    (.setFindDetails overlay/waveform-finder true)
    (.start (CrateDigger/getInstance))
    (.start overlay/metadata-finder)
    (.start (BeatGridFinder/getInstance))
    (when-not guest (.start analysis))
    (.start overlay/waveform-finder)
    (.start overlay/time-finder)
    (.start beats)
    (reset! ready true)
    (println "Beat Link online as player" (.getDeviceNumber cdj) "on" (.getLocalAddress cdj))))

(defn run []
  ;; A subscription asks Beat Link to fetch optional song structure asynchronously.
  (when-not guest
    (.addAnalysisTagListener analysis (reify AnalysisTagListener (analysisChanged [_ _])) ".EXT" "PSSI"))
  (.start finder)
  (.addBeatListener beats
    (reify BeatListener
      (newBeat [_ event]
        (when (accepted? event)
          (swap! events update (.getDeviceNumber event)
                 #(-> % (assoc :beat event) (update :beat-count (fnil inc 0))))))))
  (.addPrecisePositionListener beats
    (reify PrecisePositionListener
      (positionReported [_ event]
        (when (accepted? event)
          (swap! events update (.getDeviceNumber event)
                 #(-> % (assoc :position event) (update :positions (fnil inc 0))))))))
  (http/run-server handler {:ip "127.0.0.1" :port 17081})
  (println "Waiting for PRO DJ LINK players")
  (while true
    (let [devices (.getCurrentDevices finder)]
      (when (and guest (some (complement accepted?) devices))
        (throw (Exception. "Another DJ network is active. Stop the lab before using live equipment.")))
      (when-not (.isRunning cdj)
        (reset! ready false)
        (reset! structures {})
        (reset! events {})
        (when (seq devices)
          (try (connect)
               (catch Exception e
                 (.printStackTrace e)
                 (.stop cdj)
                 (Thread/sleep 2000))))))
    (Thread/sleep 500)))

(try (run) (catch Throwable t (.printStackTrace t) (System/exit 1)))
