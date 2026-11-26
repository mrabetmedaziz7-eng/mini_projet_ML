window.__appLoaded = true;

(function () {
  const API_BASE =
    window.location.port === "8000" || window.location.pathname === "/"
      ? window.location.origin
      : "http://127.0.0.1:8000";

  if (API_BASE !== window.location.origin) {
    document.getElementById("swagger-link").href = `${API_BASE}/docs`;
    document.getElementById("redoc-link").href = `${API_BASE}/redoc`;
  }

  let currentMode = "text";

  const tabs = document.querySelectorAll(".tab");
  const panels = {
    text: document.getElementById("panel-text"),
    image: document.getElementById("panel-image"),
    audio: document.getElementById("panel-audio"),
  };
  const autoRouteCheckbox = document.getElementById("auto-route");
  const endpointBadge = document.getElementById("endpoint-badge");
  const form = document.getElementById("predict-form");
  const submitBtn = document.getElementById("submit-btn");
  const statusMsg = document.getElementById("status-msg");
  const errorBox = document.getElementById("error-box");
  const resultCard = document.getElementById("result-card");

  const texteInput = document.getElementById("texte-input");
  const imageInput = document.getElementById("image-input");
  const audioInput = document.getElementById("audio-input");
  const imagePreviewWrap = document.getElementById("image-preview-wrap");
  const imagePreview = document.getElementById("image-preview");
  const audioPreviewWrap = document.getElementById("audio-preview-wrap");
  const audioPreview = document.getElementById("audio-preview");

  function updateEndpointBadge() {
    if (autoRouteCheckbox.checked) {
      endpointBadge.textContent = "POST /predict";
    } else {
      endpointBadge.textContent = `POST /predict/${currentMode}`;
    }
  }

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      currentMode = tab.dataset.mode;
      tabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", active ? "true" : "false");
      });
      Object.entries(panels).forEach(([mode, panel]) => {
        panel.classList.toggle("active", mode === currentMode);
      });
      errorBox.classList.add("hidden");
      updateEndpointBadge();
    });
  });

  autoRouteCheckbox.addEventListener("change", updateEndpointBadge);

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      texteInput.value = chip.dataset.sample || "";
    });
  });

  imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];
    if (!file) {
      imagePreviewWrap.classList.add("hidden");
      return;
    }
    imagePreview.src = URL.createObjectURL(file);
    imagePreviewWrap.classList.remove("hidden");
  });

  audioInput.addEventListener("change", () => {
    const file = audioInput.files[0];
    if (!file) {
      audioPreviewWrap.classList.add("hidden");
      return;
    }
    audioPreview.src = URL.createObjectURL(file);
    audioPreviewWrap.classList.remove("hidden");
  });

  function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
    resultCard.classList.add("hidden");
  }

  function showResult(data) {
    errorBox.classList.add("hidden");
    const pct = Math.round((Number(data.confiance) || 0) * 1000) / 10;

    document.getElementById("res-source").textContent = data.source;
    const sentEl = document.getElementById("res-sentiment");
    sentEl.textContent = data.sentiment_predit;
    sentEl.className = `sentiment-badge sentiment-${data.sentiment_predit}`;

    document.getElementById("res-confidence").textContent = `${pct.toFixed(1)} %`;
    const fill = document.getElementById("progress-fill");
    fill.style.width = `${Math.min(100, Math.max(0, pct))}%`;
    fill.className = `progress-fill fill-${data.sentiment_predit}`;
    document.getElementById("progress-bar-role").setAttribute("aria-valuenow", String(Math.round(pct)));

    document.getElementById("res-text").textContent = data.texte_extrait;
    document.getElementById("res-json").textContent = JSON.stringify(data, null, 2);
    resultCard.classList.remove("hidden");
  }

  function formatApiError(payload, status) {
    if (!payload || !payload.detail) {
      return `Erreur HTTP ${status}`;
    }
    if (typeof payload.detail === "string") {
      return payload.detail;
    }
    if (Array.isArray(payload.detail)) {
      return payload.detail.map((item) => item.msg || JSON.stringify(item)).join(" | ");
    }
    return JSON.stringify(payload.detail);
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorBox.classList.add("hidden");

    const useAuto = autoRouteCheckbox.checked;
    const url = useAuto ? `${API_BASE}/predict` : `${API_BASE}/predict/${currentMode}`;
    let fetchOptions;

    if (currentMode === "text") {
      const texte = texteInput.value.trim();
      if (!texte) {
        showError("Veuillez saisir un avis texte avant de lancer l'analyse.");
        return;
      }
      fetchOptions = {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ texte }),
      };
    } else if (currentMode === "image") {
      const file = imageInput.files[0];
      if (!file) {
        showError("Veuillez sélectionner un fichier image.");
        return;
      }
      const fd = new FormData();
      fd.append("file", file);
      fetchOptions = { method: "POST", body: fd };
    } else {
      const file = audioInput.files[0];
      if (!file) {
        showError("Veuillez sélectionner un fichier audio.");
        return;
      }
      const fd = new FormData();
      fd.append("file", file);
      fetchOptions = { method: "POST", body: fd };
    }

    submitBtn.disabled = true;
    statusMsg.textContent = "Analyse en cours...";

    try {
      const resp = await fetch(url, fetchOptions);
      const data = await resp.json();
      if (!resp.ok) {
        showError(`Erreur ${resp.status} : ${formatApiError(data, resp.status)}`);
        return;
      }
      showResult(data);
    } catch (err) {
      showError(
        `Impossible de contacter l'API (${API_BASE}). Vérifiez qu'uvicorn est démarré.`
      );
    } finally {
      submitBtn.disabled = false;
      statusMsg.textContent = "";
    }
  });
})();
