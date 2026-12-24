;; Opt-in Lumi rehearsal only. Read rekordbox analysis through Beat Link.
;; Return a track map indexed by the IDs assigned to Lumi's two loaded tracks.
(import '[org.deepsymmetry.beatlink CdjStatus$TrackSourceSlot]
        '[org.deepsymmetry.beatlink.data BeatGrid CueList DataReference
          WaveformPreview WaveformDetail WaveformPreviewComponent]
        '[org.deepsymmetry.cratedigger.pdb RekordboxAnlz])

(defn rehearsal-track [{:keys [id title artist duration bpm]} paths tags]
  (let [path (get paths (str id))
        ref (DataReference. 1 CdjStatus$TrackSourceSlot/USB_SLOT (int id))
        dat (RekordboxAnlz/fromFile path)
        ext (RekordboxAnlz/fromFile (str (subs path 0 (- (count path) 4)) ".EXT"))]
    (try
      (let [grid (BeatGrid. ref dat)
            detail (WaveformDetail. ref ext)
            preview (WaveformPreview. ref ext)
            cues (CueList. ext)
            structure (some #(song-structure (.body %) grid) (.sections ext))]
        (when (or (> (Math/abs (long (- (.getTotalTime detail) duration))) 50)
                  (not= (.getBpm grid 1) (* 100 bpm)))
          (throw (Exception. (str "Mismatched rekordbox analysis for " title))))
        (println "Rehearsal analysis ready:" id title (.getFrameCount detail) "frames")
        [id {:track (merge {:id id :title title :artist artist :duration (/ duration 1000.0)}
                           (get tags (str id)) structure)
             :detail detail :preview preview :grid grid :cues cues}])
      (finally (.close (._io dat)) (.close (._io ext))))))

(let [paths (cheshire.core/parse-string (slurp "rehearsal.json"))
      tags (some-> (nth *command-line-args* 2 nil) cheshire.core/parse-string)]
  (into {} (map #(rehearsal-track % paths tags)
                (cheshire.core/parse-string (slurp "guest/tracks.json") true))))
