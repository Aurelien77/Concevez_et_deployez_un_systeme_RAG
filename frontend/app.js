const API_URL = "/ask";

const form = document.getElementById("chatForm");
const input = document.getElementById("questionInput");
const chatWindow = document.getElementById("chatWindow");
const sendBtn = document.getElementById("sendBtn");
const statusEl = document.getElementById("status");
const logBox = document.getElementById("rag-logs");

const logsBtn = document.getElementById("logsBtn");
const logsModal = document.getElementById("logsModal");
const modalLogs = document.getElementById("modalLogs");
const closeBtn = document.querySelector(".close");

let phaseInterval = null;
let historique = [];
let derniersLogs = [];
let historiqueLogs = [];  // historique complet des logs

function addMessage(text, isUser = false) {
  const msg = document.createElement("div");
  msg.className = `message ${isUser ? "user" : "bot"}`;

  // Échappe le HTML pour qu'il s'affiche comme du texte
  const safeText = String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\n/g, "<br>");

  msg.innerHTML = `
    <div class="avatar">${isUser ? "Vous" : "AI"}</div>
    <div class="bubble">${safeText}</div>
  `;

  chatWindow.appendChild(msg);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

// Affiche les images des événements trouvés
function addImages(evenements) {
  const avecImage = evenements.filter(ev => /^https?:\/\//i.test(ev.image || ""));
  if (avecImage.length === 0) return;

  const gallery = document.createElement("div");
  gallery.className = "gallery";

  avecImage.forEach(ev => {
    const link = document.createElement("a");
    link.href = ev.image;
    link.target = "_blank";
    link.rel = "noopener noreferrer";

    const img = document.createElement("img");
    img.alt = ev.titre || "Événement";
    img.onload = () => { chatWindow.scrollTop = chatWindow.scrollHeight; };
    img.onerror = () => link.remove();  // lien mort : on retire la vignette
    img.src = ev.image;

    const caption = document.createElement("span");
    caption.textContent = ev.titre || "";

    link.append(img, caption);
    gallery.appendChild(link);
  });

  chatWindow.appendChild(gallery);
  chatWindow.scrollTop = chatWindow.scrollHeight;
}

function setLoading(loading) {
  sendBtn.disabled = loading;
  input.disabled = loading;
  statusEl.textContent = loading ? "● Génération..." : "● Connecté";
  statusEl.style.color = loading ? "#ffaa00" : "#00ff9d";
}

function showPhase(text) {
  logBox.innerHTML = `<div class="phase">${text}</div>`;
  logBox.style.display = "block";
}

function startThinkingPhases() {
  const phases = [
    "En cours de réflexion...",
    "Analyse de la question...",
    "Recherche dans les événements...",
    "Évaluation des résultats...",
    "Génération de la réponse...",
    "Je vais bientôt vous répondre...",
  ];

  let index = 0;
  showPhase(phases[0]);

  phaseInterval = setInterval(() => {
    index = (index + 1) % phases.length;
    showPhase(phases[index]);
  }, 900);
}

function stopThinkingPhases() {
  if (phaseInterval) {
    clearInterval(phaseInterval);
    phaseInterval = null;
  }
}

function showSearchLogs(logs) {
  stopThinkingPhases();
  derniersLogs = logs || [];

  // Ajoute les nouveaux logs à l'historique global
  if (derniersLogs.length > 0) {
    historiqueLogs.push("──────── Nouvelle recherche ────────");
    historiqueLogs.push(...derniersLogs);
  }

  // Petite fenêtre en haut à gauche (derniers logs seulement)
  logBox.innerHTML = "";
  logBox.style.display = "block";

  if (derniersLogs.length === 0) {
    logBox.innerHTML = "<em>Aucun log de recherche</em>";
  } else {
    derniersLogs.forEach(line => {
      const div = document.createElement("div");
      div.textContent = line;
      logBox.appendChild(div);
    });
  }
  logBox.scrollTop = logBox.scrollHeight;

  // Met à jour la modale si elle est ouverte
  if (logsModal && logsModal.style.display === "block") {
    afficherLogsDansModale();
  }
}

function afficherLogsDansModale() {
  if (!modalLogs) return;
  modalLogs.innerHTML = "";

  if (historiqueLogs.length === 0) {
    modalLogs.innerHTML = "<em>Aucun log pour le moment</em>";
    return;
  }

  historiqueLogs.forEach(line => {
    const div = document.createElement("div");
    div.textContent = line;
    div.style.marginBottom = "4px";
    if (line.startsWith("────────")) {
      div.style.color = "#00f0ff";
      div.style.margin = "14px 0 8px 0";
      div.style.fontWeight = "bold";
    }
    modalLogs.appendChild(div);
  });

  // Scroll automatique vers le bas
  modalLogs.scrollTop = modalLogs.scrollHeight;
}

function hideSearchLogs() {
  setTimeout(() => {
    logBox.style.display = "none";
  }, 8000);
}

// === Gestion de la modale ===
if (logsBtn) {
  logsBtn.addEventListener("click", () => {
    afficherLogsDansModale();
    logsModal.style.display = "block";
  });
}

if (closeBtn) {
  closeBtn.addEventListener("click", () => {
    logsModal.style.display = "none";
  });
}

window.addEventListener("click", (e) => {
  if (e.target === logsModal) {
    logsModal.style.display = "none";
  }
});

// === Envoi du formulaire ===
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (!question) return;

  addMessage(question, true);
  input.value = "";
  setLoading(true);
  startThinkingPhases();

  historique.push({ role: "user", content: question });

  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        historique: historique.slice(-6)
      }),

      signal: AbortSignal.timeout(600000)
    });

    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      const detail = typeof body.detail === "string" ? body.detail : "Erreur API";
      throw new Error(`${detail} (HTTP ${res.status})`);
    }

    const data = await res.json();
    showSearchLogs(data.logs || []);
    addMessage(data.reponse || "Aucune réponse.");
    addImages(data.evenements || []);

    historique.push({ role: "assistant", content: data.reponse });

    hideSearchLogs();
  } catch (err) {
    let message;
    if (err.name === "TimeoutError") {
      message = "La génération a dépassé 10 minutes.";
    } else if (err instanceof TypeError) {
      message = "Impossible de joindre le serveur.";
    } else {
      message = err.message;
    }
    showSearchLogs([message]);
    addMessage(message);
    console.error(err);
  } finally {
    setLoading(false);
    input.focus();
  }
});

input.focus();