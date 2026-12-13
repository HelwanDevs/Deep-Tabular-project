const form = document.getElementById("features");
const modelSelect = document.getElementById("model");
const seedSelect = document.getElementById("seed");
const predictButton = document.getElementById("predict");

let models = [];

function updateStatus(message) {
  document.getElementById("status").textContent = message;
}

async function request(url, body) {
  const options = {};

  if (body) {
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }

  const response = await fetch(url, options);
  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || data.error || "Request failed");
  }

  return data;
}

function updateSeeds(preferredSeed) {
  const model = models.find((model) => model.id === modelSelect.value);
  seedSelect.replaceChildren();

  if (model) {
    for (const seed of model.seeds) {
      const option = document.createElement("option");
      option.value = seed;
      option.textContent = seed;
      seedSelect.appendChild(option);
    }
  }

  seedSelect.disabled = !model || model.seeds.length === 0;

  if (model && model.seeds.includes(Number(preferredSeed))) {
    seedSelect.value = preferredSeed;
  }

  predictButton.disabled = !modelSelect.value || !seedSelect.value;
}

async function loadModels() {

  try {
    const data = await request("/api/models");
    models = data.models;
    modelSelect.replaceChildren();

    for (const model of models) {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.label;
      modelSelect.appendChild(option);
    }

    modelSelect.disabled = models.length === 0;

    if (data.default_model) {
      modelSelect.value = data.default_model;
    } else if (models.length > 0) {
      modelSelect.value = models[0].id;
    }

    updateSeeds(data.default_seed);
    updateStatus(data.status || "Models loaded");
  } catch (error) {
    updateStatus(error.message);
    alert("Failed to load models: " + error.message);
  }

}

async function predict() {
  predictButton.disabled = true;
  updateStatus("Loading model...");

  try {
    const values = {};
    const formData = new FormData(form);

    formData.forEach(function (value, name) {
      values[name] = Number(value);
    });

    const result = await request("/api/predict", {
      model: modelSelect.value,
      seed: Number(seedSelect.value),
      values: values,
    });

    document.getElementById("result-label").textContent = result.result.label;

    document.getElementById("result-probability").textContent =
      ((result.result.p1) * 100).toFixed(2) + "%";
    updateStatus(result.status || "Inference completed");
  } catch (error) {
    updateStatus(error.message);
    alert("Prediction failed: " + error.message);
  }

  predictButton.disabled = !modelSelect.value || !seedSelect.value;
}

function updateBinaryButtons(group) {
  const input = group.querySelector('input[type="hidden"]');
  const buttons = group.querySelectorAll("button");

  for (const button of buttons) {
    const isSelected = button.value === input.value;
    button.classList.toggle("selected", isSelected);
    button.setAttribute("aria-pressed", isSelected);
  }
}

form.addEventListener("click", function (event) {
  const button = event.target.closest(".button-group button");

  if (!button) {
    return;
  }

  const group = button.closest(".button-group");
  const input = group.querySelector('input[type="hidden"]');
  input.value = button.value;
  updateBinaryButtons(group);
});

document.getElementById("load-models").addEventListener("click", loadModels);
modelSelect.addEventListener("change", function () {
  updateSeeds();
});
predictButton.addEventListener("click", predict);

document.getElementById("reset").addEventListener("click", function () {
  form.reset();

  const groups = document.querySelectorAll(".button-group");
  for (const group of groups) {
    updateBinaryButtons(group);
  }

  document.getElementById("result-label").textContent = "—";
  document.getElementById("result-probability").textContent = "—";
  updateStatus("Values reset");
});
