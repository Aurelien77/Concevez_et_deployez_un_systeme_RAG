const API_URL = "http://localhost:8000/ask";

const form = document.getElementById("chatForm");
const input = document.getElementById("questionInput");
const chatWindow = document.getElementById("chatWindow");
const sendBtn = document.getElementById("sendBtn");
const statusEl = document.getElementById("status");
const logBox = document.getElementById("rag-logs");

let phaseInterval = null;

function addMessage(text, isUser = false) {
  const msg = document.createElement("div");
  msg.className = `message ${isUser ? "user" : "bot"}`;

  msg.innerHTML = `
    <div class="avatar">${isUser ? "Vous" : "AI"}</div>
    <div class="bubble">${text.replace(/\n/g, "<br>")}</div>
  `;

  chatWindow.appendChild(msg);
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
    "Génération de la réponse..."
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
  logBox.innerHTML = "";
  logBox.style.display = "block";

  if (!logs || logs.length === 0) {
    logBox.innerHTML = "<em>Aucun log de recherche</em>";
    return;
  }

  logs.forEach(line => {
    const div = document.createElement("div");
    div.textContent = line;
    logBox.appendChild(div);
  });

  logBox.scrollTop = logBox.scrollHeight;
}

function hideSearchLogs() {
  setTimeout(() => {
    logBox.style.display = "none";
  }, 10000);
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (!question) return;

  addMessage(question, true);
  input.value = "";
  setLoading(true);
  startThinkingPhases();

  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    if (!res.ok) throw new Error("Erreur API");

    const data = await res.json();
    showSearchLogs(data.logs || []);
    addMessage(data.reponse || "Aucune réponse.");
    hideSearchLogs();
  } catch (err) {
    stopThinkingPhases();
    showSearchLogs(["Erreur de connexion à l'API"]);
    addMessage("Erreur de connexion à l'API. Vérifiez que le serveur est lancé.");
    console.error(err);
  } finally {
    setLoading(false);
    input.focus();
  }
});

input.focus();