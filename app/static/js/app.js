const itemForm = document.getElementById("itemForm");
const itemKind = document.getElementById("itemKind");
const priorityField = document.getElementById("priorityField");
const dateField = document.getElementById("dateField");
const timeField = document.getElementById("timeField");
const repeatField = document.getElementById("repeatField");
const seedButton = document.getElementById("seedButton");
const formMessage = document.getElementById("formMessage");
const titleInput = document.getElementById("title");
const scheduledDateInput = document.getElementById("scheduledDate");
const scheduledTimeInput = document.getElementById("scheduledTime");

const calendarGrid = document.getElementById("calendarGrid");
const alertsList = document.getElementById("alertsList");
const chart = document.getElementById("chart");
const todayList = document.getElementById("todayList");
const completedList = document.getElementById("completedList");
const habitList = document.getElementById("habitList");
const eventList = document.getElementById("eventList");
const modelSignals = document.getElementById("modelSignals");

const scoreTargets = {
  stability: document.getElementById("stabilityScore"),
  drift: document.getElementById("driftScore"),
  deviation: document.getElementById("deviationScore"),
};

const scoreBars = {
  stability: document.getElementById("stabilityBar"),
  drift: document.getElementById("driftBar"),
  deviation: document.getElementById("deviationBar"),
};

const summaryTargets = {
  primaryIntent: document.getElementById("primaryIntent"),
  activeGoal: document.getElementById("activeGoal"),
  entryCount: document.getElementById("entryCount"),
  monthLabel: document.getElementById("monthLabel"),
  todayProgress: document.getElementById("todayProgress"),
  highPriorityOpenCount: document.getElementById("highPriorityOpenCount"),
};

function escapeHtml(value) {
  return String(value || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatTimestamp(value) {
  if (!value) {
    return "Unscheduled";
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString("en-IN", {
        dateStyle: "medium",
        timeStyle: "short",
      });
}

function formatSchedule(item) {
  if (item.item_kind === "TASK") {
    return "Due today";
  }
  if (item.item_kind === "HABIT") {
    return "Habit";
  }
  if (!item.scheduled_date) {
    return "No schedule set";
  }
  return item.scheduled_time ? `${item.scheduled_date} at ${item.scheduled_time}` : item.scheduled_date;
}

function formatRepeat(item) {
  if (item.item_kind !== "HABIT") {
    return "";
  }
  return item.repeat_frequency === "daily"
    ? "Daily"
    : item.repeat_frequency === "weekly"
      ? "Weekly"
      : "Monthly";
}

function priorityOptions(current) {
  return ["high", "medium", "low"]
    .map((value) => `<option value="${value}" ${value === current ? "selected" : ""}>${value}</option>`)
    .join("");
}

function itemCard(item, options = {}) {
  const compact = options.compact || false;
  return `
    <article class="planner-card ${item.is_completed ? "completed" : ""}">
      <div class="planner-top">
        <label class="completion-control">
          <input type="checkbox" data-action="complete" data-id="${item.id}" ${item.is_completed ? "checked" : ""}>
          <span>${item.is_completed ? "Done" : "Open"}</span>
        </label>
        <div class="item-labels">
          <span class="item-kind">${item.item_kind}</span>
          ${item.item_kind !== "HABIT" ? `<span class="priority-label ${item.priority}">${item.priority} priority</span>` : ""}
          <button class="delete-button" data-action="delete" data-id="${item.id}" type="button">Delete</button>
        </div>
      </div>
      <div class="planner-main">
        <div>
          <h3>${escapeHtml(item.title)}</h3>
          <p>${escapeHtml(item.details || "No additional notes.")}</p>
        </div>
        ${
          item.item_kind !== "HABIT"
            ? `
              <label class="priority-select">
                Priority
                <select data-action="priority" data-id="${item.id}">
                  ${priorityOptions(item.priority)}
                </select>
              </label>
            `
            : ""
        }
      </div>
      <div class="planner-meta ${compact ? "compact-meta" : ""}">
        <span><strong>Intent:</strong> ${escapeHtml(item.intent_label)}</span>
        <span><strong>Category:</strong> ${escapeHtml(item.category)}</span>
        <span><strong>Schedule:</strong> ${escapeHtml(formatSchedule(item))}</span>
        ${item.item_kind === "HABIT" ? `<span><strong>Repeat:</strong> ${formatRepeat(item)}</span>` : ""}
        <span><strong>Logged:</strong> ${escapeHtml(formatTimestamp(item.created_at))}</span>
      </div>
    </article>
  `;
}

function renderCollection(target, items, emptyMessage, options = {}) {
  if (!items.length) {
    target.className = "planner-list empty-state";
    target.textContent = emptyMessage;
    return;
  }

  target.className = "planner-list";
  target.innerHTML = items.map((item) => itemCard(item, options)).join("");
}

function renderAlerts(alerts) {
  if (!alerts.length) {
    alertsList.className = "stack-list empty-state";
    alertsList.textContent = "No alerts yet.";
    return;
  }

  alertsList.className = "stack-list";
  alertsList.innerHTML = alerts
    .map(
      (alert) => `
        <article class="alert-item ${alert.severity}">
          <div class="alert-top">
            <strong>${alert.severity.toUpperCase()} deviation</strong>
            <span>${escapeHtml(formatTimestamp(alert.timestamp))}</span>
          </div>
          <div>${escapeHtml(alert.message)}</div>
        </article>
      `
    )
    .join("");
}

function renderChart(points) {
  if (!points.length) {
    chart.className = "chart empty-state";
    chart.textContent = "Weekly graph will appear after items are added.";
    return;
  }
  const width = 760;
  const height = 260;
  const padding = 32;
  const maxValue = 100;
  const stepX = points.length > 1 ? (width - padding * 2) / (points.length - 1) : 0;

  const toPoint = (value, index) => {
    const x = padding + stepX * index;
    const y = height - padding - ((value / maxValue) * (height - padding * 2));
    return `${x},${y}`;
  };

  const focusPath = points.map((point, index) => toPoint(point.rate, index)).join(" ");
  const yTicks = [0, 25, 50, 75, 100];

  chart.className = "chart line-chart";
  chart.innerHTML = `
    <div class="chart-legend">
      <span><i class="legend-dot focus-dot"></i> Focus level %</span>
    </div>
    <svg viewBox="0 0 ${width} ${height}" class="line-chart-svg" aria-label="Past 7 days focus level line graph">
      ${yTicks.map((tick) => {
        const y = height - padding - ((tick / maxValue) * (height - padding * 2));
        return `
          <line x1="${padding}" y1="${y}" x2="${width - padding}" y2="${y}" class="grid-line"></line>
          <text x="${padding - 10}" y="${y + 4}" text-anchor="end" class="axis-text">${tick}%</text>
        `;
      }).join("")}
      <polyline points="${focusPath}" class="line focus-line" fill="none"></polyline>
      ${points.map((point, index) => {
        const [focusX, focusY] = toPoint(point.rate, index).split(",");
        const labelX = padding + stepX * index;
        return `
          <circle cx="${focusX}" cy="${focusY}" r="5" class="focus-point"></circle>
          <text x="${focusX}" y="${Number(focusY) - 10}" text-anchor="middle" class="point-text">${point.rate}%</text>
          <text x="${focusX}" y="${Number(focusY) + 18}" text-anchor="middle" class="count-text">${point.completed}/${point.entered}</text>
          <text x="${labelX}" y="${height - 8}" text-anchor="middle" class="axis-text">${escapeHtml(point.label)}</text>
        `;
      }).join("")}
    </svg>
  `;
}

function renderCalendar(month) {
  summaryTargets.monthLabel.textContent = month.label;
  calendarGrid.innerHTML = month.days
    .map((day) => {
      const date = new Date(day.date);
      const startColumn = day.day === 1 ? `style="grid-column:${date.getDay() + 1}"` : "";
      return `
        <article class="calendar-day ${day.is_today ? "today" : ""}" ${startColumn}>
          <div class="calendar-day-top">
            <strong>${day.day}</strong>
            ${day.count ? `<span class="count-dot">${day.count}</span>` : ""}
          </div>
          <div class="calendar-day-body">
            <span>${day.weekday}</span>
            <small>${day.count === 1 ? "1 item" : `${day.count} items`}</small>
          </div>
        </article>
      `;
    })
    .join("");
}

function setScoreBar(target, score) {
  const value = Math.max(0, Math.min(100, score));
  target.style.width = `${value}%`;
  target.parentElement.setAttribute("aria-valuenow", value);
}

function renderDashboard(payload) {
  const { planner, analysis } = payload;

  renderCalendar(planner.month);
  renderCollection(todayList, planner.today_items, "No items for today.");
  renderCollection(completedList, planner.completed_items, "No completed items yet.");
  renderCollection(habitList, planner.habits, "No habits yet.", { compact: true });
  renderCollection(eventList, planner.upcoming_events, "No events scheduled.", { compact: true });
  renderAlerts(analysis.alerts);
  renderChart(analysis.timeline_points);

  scoreTargets.stability.textContent = `${analysis.scores.stability}%`;
  scoreTargets.drift.textContent = `${analysis.scores.drift}%`;
  scoreTargets.deviation.textContent = `${analysis.scores.deviation}%`;
  setScoreBar(scoreBars.stability, analysis.scores.stability);
  setScoreBar(scoreBars.drift, analysis.scores.drift);
  setScoreBar(scoreBars.deviation, analysis.scores.deviation);

  summaryTargets.primaryIntent.textContent = analysis.summary.primary_category;
  summaryTargets.activeGoal.textContent = analysis.summary.stated_goal || "No focus item";
  summaryTargets.entryCount.textContent = analysis.summary.entry_count;
  summaryTargets.todayProgress.textContent = `${planner.stats.today_completed} / ${planner.stats.today_total} done`;
  summaryTargets.highPriorityOpenCount.textContent = planner.stats.high_priority_open;
  seedButton.hidden = payload.items.length > 0;
  const clusterRows = (analysis.clusters?.clusters || []).map((day) => `${escapeHtml(day.label)}: ${escapeHtml(day.cluster)}`).join(" · ") || "No daily data yet";
  const predictions = Object.entries(analysis.predictions || {}).map(([id, value]) => {
    const item = payload.items.find((entry) => String(entry.id) === id);
    return item ? `${escapeHtml(item.title)}: ${Math.round(value * 100)}%` : "";
  }).filter(Boolean).join(" · ") || "Add tasks to estimate completion";
  modelSignals.innerHTML = `<p><span>Daily clusters:</span> <strong>${clusterRows}</strong></p><p><span>Completion estimates (${escapeHtml(analysis.prediction_method || "fallback")}):</span> <strong>${predictions}</strong></p><p><span>Intent classifier:</span> <strong>TF-IDF + Logistic Regression</strong></p>`;
}

async function loadDashboard() {
  const response = await fetch("/api/dashboard");
  const payload = await response.json();
  if (response.ok && payload.ok) renderDashboard(payload.data);
}

function syncFormVisibility() {
  const kind = itemKind.value;
  const isTask = kind === "TASK";
  const isHabit = kind === "HABIT";
  const isEvent = kind === "EVENT";

  priorityField.style.display = isHabit ? "none" : "grid";
  dateField.style.display = isEvent ? "grid" : "none";
  timeField.style.display = isEvent ? "grid" : "none";
  repeatField.style.display = isHabit ? "grid" : "none";
  scheduledDateInput.required = isEvent;
  scheduledTimeInput.required = isEvent;
}

async function patchItem(id, body) {
  const response = await fetch(`/api/items/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const payload = await response.json();
  if (response.ok && payload.ok) renderDashboard(payload.data);
}

async function removeItem(id) {
  const response = await fetch(`/api/items/${id}`, { method: "DELETE" });
  const payload = await response.json();
  if (response.ok && payload.ok) renderDashboard(payload.data);
}

document.addEventListener("change", async (event) => {
  const target = event.target;

  if (target.dataset.action === "complete") {
    await patchItem(target.dataset.id, { is_completed: target.checked });
  }

  if (target.dataset.action === "priority") {
    await patchItem(target.dataset.id, { priority: target.value });
  }
});

document.addEventListener("click", async (event) => {
  const target = event.target;
  if (target.dataset.action === "delete") {
    await removeItem(target.dataset.id);
  }
});

itemForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  formMessage.hidden = true;
  formMessage.textContent = "";

  const kind = document.getElementById("itemKind").value;
  const payload = {
    item_kind: kind,
    title: document.getElementById("title").value.trim(),
    details: document.getElementById("details").value.trim(),
    priority: kind === "HABIT" ? "medium" : document.getElementById("priority").value,
  };
  if (kind === "EVENT") {
    payload.scheduled_date = scheduledDateInput.value;
    payload.scheduled_time = scheduledTimeInput.value;
  }
  if (kind === "HABIT") {
    payload.repeat_frequency = document.getElementById("repeatFrequency").value;
  }

  if (!payload.title) {
    formMessage.textContent = "Enter a title before saving.";
    formMessage.hidden = false;
    return;
  }

  const saveButton = itemForm.querySelector('[type="submit"]');
  saveButton.disabled = true;
  saveButton.textContent = "Saving...";
  try {
    const response = await fetch("/api/items", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const responsePayload = await response.json();
    if (!response.ok || !responsePayload.ok) {
      formMessage.textContent = responsePayload.error || "The item could not be saved.";
      formMessage.hidden = false;
      return;
    }

    itemForm.reset();
    itemKind.value = "TASK";
    syncFormVisibility();
    renderDashboard(responsePayload.data.dashboard);
  } catch (error) {
    formMessage.textContent = "Could not reach GoalPulse. Check that the server is running, then try again.";
    formMessage.hidden = false;
  } finally {
    saveButton.disabled = false;
    saveButton.textContent = "Save Item";
  }
});

itemKind.addEventListener("change", syncFormVisibility);
seedButton.addEventListener("click", async () => {
  const response = await fetch("/api/seed", { method: "POST" });
  const payload = await response.json();
  if (response.ok && payload.ok) renderDashboard(payload.data);
  else window.alert(payload.error || "Could not load demo data.");
});

syncFormVisibility();
loadDashboard();
