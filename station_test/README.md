# Station test set (optional, protected)

Own photos from the station's top-down camera, 50-100 images, YOLO format, the same 4 classes
(0 Recycle, 1 Waste-to-Energy (RDF), 2 General, 3 Refused).

    station_test/images/<name>.jpg
    station_test/labels/<name>.txt      # one line per object: class cx cy w h (normalised)

It is read once, for the final report: `--split station --final`. While `images/` is empty every
station column stays `pending`. Never train, calibrate or choose thresholds on these photos.
