const LEAFLET_CSS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
const LEAFLET_JS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js";

let leafletPromise = null;

function ensureLeafletCss(el) {
  const root = el.getRootNode();
  const target = root instanceof ShadowRoot ? root : document.head;
  if (!target.querySelector(`link[href="${LEAFLET_CSS}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = LEAFLET_CSS;
    target.appendChild(link);
  }
  if (root instanceof ShadowRoot && !document.head.querySelector(`link[href="${LEAFLET_CSS}"]`)) {
    const docLink = document.createElement("link");
    docLink.rel = "stylesheet";
    docLink.href = LEAFLET_CSS;
    document.head.appendChild(docLink);
  }
}

function loadLeaflet() {
  if (window.L) return Promise.resolve(window.L);
  if (leafletPromise) return leafletPromise;
  leafletPromise = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = LEAFLET_JS;
    script.onload = () => resolve(window.L);
    script.onerror = (err) => reject(err);
    document.head.appendChild(script);
  });
  return leafletPromise;
}

function render({ model, el }) {
  ensureLeafletCss(el);

  const root = document.createElement("div");
  root.className = "morocco-map-root";
  root.style.height = `${model.get("height_px") || 520}px`;

  const canvas = document.createElement("div");
  canvas.className = "morocco-map-canvas";
  root.appendChild(canvas);

  const toolbar = document.createElement("div");
  toolbar.className = "morocco-map-toolbar";
  const statusSpan = document.createElement("span");
  const zoomBtn = document.createElement("button");
  zoomBtn.className = "morocco-map-btn";
  zoomBtn.textContent = "Zoom to selected";
  const resetBtn = document.createElement("button");
  resetBtn.className = "morocco-map-btn";
  resetBtn.textContent = "Fit all";
  toolbar.append(statusSpan, zoomBtn, resetBtn);
  root.appendChild(toolbar);
  el.appendChild(root);

  let map = null;
  let boundsLayer = null;
  let centroidsLayer = null;
  let layerControl = null;
  let resizeObserver = null;
  const layerById = new Map();
  let centroidsUserEnabled = true;

  function updateStatus() {
    const bid = model.get("selected_bound_id") || "—";
    statusSpan.innerHTML = `Selected: <span class="morocco-map-badge">${bid}</span> · click any block to inspect`;
  }

  function stylePolygon(feature) {
    const props = feature.properties || {};
    const isSel = props.bound_id === model.get("selected_bound_id");
    return {
      color: isSel ? "#ef4444" : (props._color || "#ff9800"),
      weight: isSel ? 3.5 : 2.0,
      fillColor: isSel ? "#ef4444" : (props._color || "#ff9800"),
      fillOpacity: isSel ? 0.32 : (props._fill_opacity ?? 0.28),
    };
  }

  function styleCentroid(feature) {
    const props = feature.properties || {};
    const isSel = props.bound_id === model.get("selected_bound_id");
    return {
      radius: isSel ? 8 : 5.5,
      color: isSel ? "#ffffff" : "#111827",
      weight: isSel ? 2.2 : 1.0,
      fillColor: isSel ? "#ef4444" : (props._color || "#ff9800"),
      fillOpacity: 0.92,
    };
  }

  function restyleAll() {
    if (boundsLayer) boundsLayer.setStyle(stylePolygon);
    if (centroidsLayer) {
      centroidsLayer.eachLayer((lyr) => {
        if (lyr.feature && lyr.setStyle) lyr.setStyle(styleCentroid(lyr.feature));
      });
    }
    const sel = layerById.get(model.get("selected_bound_id"));
    if (sel && sel.bringToFront) sel.bringToFront();
    updateStatus();
  }

  function syncCentroidVisibility() {
    if (!map || !centroidsLayer) return;
    const zoomedIn = map.getZoom() >= 13;
    const shouldShow = centroidsUserEnabled && !zoomedIn;
    if (shouldShow && !map.hasLayer(centroidsLayer)) {
      map.addLayer(centroidsLayer);
    } else if (!shouldShow && map.hasLayer(centroidsLayer)) {
      map.removeLayer(centroidsLayer);
    }
  }

  function selectBlock(bid) {
    if (!bid) return;
    model.set("selected_bound_id", bid);
    model.save_changes();
    restyleAll();
  }

  function rebuildData(L, fitView) {
    if (!map) return;
    if (boundsLayer) map.removeLayer(boundsLayer);
    if (centroidsLayer) map.removeLayer(centroidsLayer);
    if (layerControl) layerControl.remove();
    layerById.clear();

    const boundsData = JSON.parse(model.get("bounds_geojson") || "{}");
    const centroidsData = JSON.parse(model.get("centroids_geojson") || "{}");

    boundsLayer = L.geoJSON(boundsData, {
      style: stylePolygon,
      onEachFeature: (feature, layer) => {
        const props = feature.properties || {};
        if (props.bound_id) layerById.set(props.bound_id, layer);
        if (props._popup) layer.bindPopup(props._popup);
        layer.on("click", () => selectBlock(props.bound_id));
      },
    }).addTo(map);

    centroidsLayer = L.geoJSON(centroidsData, {
      pointToLayer: (feature, latlng) => L.circleMarker(latlng, styleCentroid(feature)),
      onEachFeature: (feature, layer) => {
        const props = feature.properties || {};
        if (props._popup) layer.bindPopup(props._popup);
        layer.on("click", () => selectBlock(props.bound_id));
      },
    });

    layerControl = L.control
      .layers(
        { "Esri Satellite": map._esriSat, OpenStreetMap: map._osm },
        {
          "Block Footprints (bound.gpkg)": boundsLayer,
          "Centroid Pins (auto-hide z≥13)": centroidsLayer,
        },
        { collapsed: false }
      )
      .addTo(map);

    syncCentroidVisibility();
    restyleAll();
    if (fitView && boundsLayer.getBounds().isValid()) {
      map.fitBounds(boundsLayer.getBounds().pad(0.08));
    }
  }

  loadLeaflet().then((L) => {
    map = L.map(canvas, { preferCanvas: true }).setView([31.8, -6.5], 6);
    map._esriSat = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Tiles &copy; Esri", maxZoom: 19 }
    ).addTo(map);
    map._osm = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap",
      maxZoom: 19,
    });

    map.on("overlayadd", (e) => {
      if (e.layer === centroidsLayer) centroidsUserEnabled = true;
    });
    map.on("overlayremove", (e) => {
      if (e.layer === centroidsLayer && map.getZoom() < 13) centroidsUserEnabled = false;
    });
    map.on("zoomend", syncCentroidVisibility);

    zoomBtn.addEventListener("click", () => {
      const lyr = layerById.get(model.get("selected_bound_id"));
      if (lyr && lyr.getBounds) map.fitBounds(lyr.getBounds().pad(0.35), { maxZoom: 17 });
    });
    resetBtn.addEventListener("click", () => {
      if (boundsLayer && boundsLayer.getBounds().isValid()) {
        map.fitBounds(boundsLayer.getBounds().pad(0.08));
      }
    });

    rebuildData(L, true);
    setTimeout(() => map && map.invalidateSize(), 150);

    resizeObserver = new ResizeObserver(() => map && map.invalidateSize());
    resizeObserver.observe(root);

    model.on("change:bounds_geojson", () => rebuildData(L, false));
    model.on("change:centroids_geojson", () => rebuildData(L, false));
    model.on("change:selected_bound_id", restyleAll);
  });

  return () => {
    if (resizeObserver) resizeObserver.disconnect();
    if (map) map.remove();
  };
}

export default { render };
