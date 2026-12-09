const statusNames = {
    waiting: "Ожидает подготовки",
    processing: "Обрабатывается",
    completed: "Завершён",
    error: "Ошибка обработки"
};
const reconstructionStageNames = {
    queued: "В очереди",
    feature_extraction: "Извлечение признаков",
    feature_matching: "Сопоставление признаков",
    sparse_reconstruction: "Разреженная реконструкция",
    image_undistortion: "Подготовка изображений",
    patch_match_stereo: "Patch Match Stereo",
    stereo_fusion: "Объединение облака точек",
    poisson_meshing: "Создание Poisson-сетки",
    completed: "Завершена",
    error: "Ошибка"
};

const projectId = window.location.pathname.split("/").filter(Boolean).pop();
let currentProject = null;
let reconstructionPoll = null;

function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return "Размер неизвестен";
    if (bytes < 1024) return `${bytes} Б`;
    const units = ["КБ", "МБ", "ГБ", "ТБ"];
    let value = bytes / 1024;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
        value /= 1024;
        unit += 1;
    }
    return `${value.toFixed(1)} ${units[unit]}`;
}

function setMessage(element, text, type = "") {
    element.textContent = text;
    element.className = `message${type ? ` ${type}` : ""}`;
}

async function requestJson(url, options = {}) {
    const response = await fetch(url, options);
    let data;
    try {
        data = await response.json();
    } catch {
        throw new Error("Сервер вернул некорректный ответ.");
    }
    if (!response.ok) {
        throw new Error(
            typeof data.detail === "string"
                ? data.detail
                : `Ошибка запроса (HTTP ${response.status}).`
        );
    }
    return data;
}

function uploadFiles(files, onProgress) {
    const formData = new FormData();
    files.forEach(file => formData.append("files", file));
    return new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.open("POST", `/api/projects/${encodeURIComponent(projectId)}/images`);
        request.upload.addEventListener("progress", event => {
            if (event.lengthComputable) {
                onProgress(Math.round((event.loaded / event.total) * 100));
            }
        });
        request.addEventListener("load", () => {
            let data;
            try {
                data = JSON.parse(request.responseText);
            } catch {
                reject(new Error("Сервер вернул некорректный ответ."));
                return;
            }
            if (request.status < 200 || request.status >= 300) {
                reject(new Error(data.detail || `Ошибка загрузки (HTTP ${request.status}).`));
                return;
            }
            resolve(data);
        });
        request.addEventListener("error", () => {
            reject(new Error("Не удалось связаться с сервером. Проверьте подключение."));
        });
        request.send(formData);
    });
}

function setProjectProcessingControls(isProcessing) {
    document.getElementById("delete-project").disabled = isProcessing;
    document.getElementById("rename-button").disabled = isProcessing;
    document.getElementById("add-files").disabled = isProcessing;
    document.getElementById("add-button").disabled =
        isProcessing || !document.getElementById("add-files").files.length;
    document.getElementById("prepare-button").disabled = isProcessing;
    document.querySelectorAll(".photo-card .danger-button").forEach(button => {
        button.disabled = isProcessing;
    });
    document.getElementById("start-reconstruction").disabled =
        isProcessing || !currentProject || !currentProject.images.length;
}

function renderProject(project) {
    currentProject = project;
    document.getElementById("project-details").hidden = false;
    document.getElementById("project-title").textContent = project.name;
    document.title = `${project.name} — сервер 3D-реконструкции`;
    document.getElementById("project-id").textContent = project.id;
    document.getElementById("project-created").textContent =
        new Date(project.created_at).toLocaleString("ru-RU");
    document.getElementById("project-image-count").textContent = project.images.length;
    document.getElementById("project-status").textContent =
        statusNames[project.status] || "Неизвестный статус";

    let processingInfo = "Обработка не запускалась.";
    if (project.status === "processing") {
        processingInfo = `Начало: ${project.processing_started_at || "не указано"}`;
    } else if (project.status === "completed") {
        processingInfo = `Завершено: ${project.processing_completed_at || "не указано"}`;
    } else if (project.status === "error") {
        processingInfo = project.processing_error || "Описание ошибки не указано.";
    }
    document.getElementById("processing-info").textContent = processingInfo;
    document.getElementById("rename-project").value = project.name;
    document.getElementById("gallery-description").textContent =
        `Фотографий в проекте: ${project.images.length}`;
    renderGallery(project);
    setProjectProcessingControls(project.status === "processing");
}

function renderGallery(project) {
    const gallery = document.getElementById("photo-gallery");
    gallery.replaceChildren();
    if (!project.images.length) {
        const empty = document.createElement("div");
        empty.className = "empty-state";
        empty.textContent = "В проекте пока нет фотографий.";
        gallery.appendChild(empty);
        return;
    }

    project.images.forEach(image => {
        const figure = document.createElement("figure");
        figure.className = "photo-card";
        const preview = document.createElement("button");
        preview.type = "button";
        preview.className = "photo-preview";
        preview.setAttribute("aria-label", `Открыть фотографию ${image.original_name || image.filename}`);

        const img = document.createElement("img");
        img.src = `/api/projects/${encodeURIComponent(project.id)}/images/${encodeURIComponent(image.filename)}`;
        img.alt = image.original_name || image.filename;
        img.loading = "lazy";
        img.addEventListener("error", () => {
            preview.disabled = true;
            preview.classList.add("photo-missing");
            const unavailable = document.createElement("span");
            unavailable.textContent = "Фотография недоступна на сервере";
            preview.replaceChildren(unavailable);
        }, { once: true });
        preview.appendChild(img);
        preview.addEventListener("click", () => openPreview(img.src, img.alt));

        const caption = document.createElement("figcaption");
        const filename = document.createElement("div");
        filename.className = "photo-filename";
        filename.textContent = image.original_name || image.filename;
        const size = document.createElement("div");
        size.className = "photo-size";
        size.textContent = formatBytes(image.size);
        const remove = document.createElement("button");
        remove.type = "button";
        remove.className = "danger-button";
        remove.textContent = "Удалить фотографию";
        remove.addEventListener("click", () => deletePhoto(image.filename));
        caption.append(filename, size, remove);
        figure.append(preview, caption);
        gallery.appendChild(figure);
    });
}

function openPreview(src, filename) {
    const dialog = document.getElementById("photo-dialog");
    document.getElementById("dialog-image").src = src;
    document.getElementById("dialog-filename").textContent = filename;
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
}

async function loadProject() {
    try {
        const project = await requestJson(`/api/projects/${encodeURIComponent(projectId)}`);
        renderProject(project);
        await refreshReconstructionStatus();
    } catch (error) {
        document.getElementById("project-title").textContent = "Проект недоступен";
        document.getElementById("photo-gallery").textContent = error.message;
    }
}

function renderReconstructionStatus(status) {
    const message = document.getElementById("reconstruction-status");
    const isProcessing = status.status === "processing";
    if (currentProject) currentProject.status = status.status;
    const statusName = statusNames[status.status] || "Неизвестный статус";
    const stageName = reconstructionStageNames[status.stage] || status.stage;

    if (status.status === "error") {
        message.textContent = `Ошибка реконструкции: ${
            status.processing_error || "описание ошибки отсутствует."
        }`;
        message.className = "preparation-result message error";
    } else if (status.status === "completed" && status.model_available) {
        message.textContent = "Реконструкция завершена. 3D-модель готова.";
        message.className = "preparation-result message success";
    } else if (isProcessing) {
        message.textContent = `Реконструкция выполняется. Этап: ${stageName || statusName}.`;
        message.className = "preparation-result message uploading";
    } else if (status.status === "completed") {
        message.textContent = "Обработка завершена, но итоговая PLY-модель недоступна.";
        message.className = "preparation-result message error";
    } else {
        message.textContent = "Реконструкция ещё не запускалась.";
        message.className = "preparation-result";
    }

    const logs = document.getElementById("reconstruction-logs");
    logs.textContent = Array.isArray(status.recent_logs)
        ? status.recent_logs.join("\n")
        : "";
    logs.hidden = !logs.textContent;
    setProjectProcessingControls(isProcessing);

    window.dispatchEvent(new CustomEvent("reconstruction-status", { detail: status }));
    if (isProcessing && reconstructionPoll === null) {
        reconstructionPoll = window.setInterval(refreshReconstructionStatus, 2000);
    } else if (!isProcessing && reconstructionPoll !== null) {
        window.clearInterval(reconstructionPoll);
        reconstructionPoll = null;
    }
}

async function refreshReconstructionStatus() {
    try {
        const status = await requestJson(
            `/api/projects/${encodeURIComponent(projectId)}/reconstruction`
        );
        renderReconstructionStatus(status);
    } catch (error) {
        setMessage(
            document.getElementById("reconstruction-status"),
            `Не удалось получить состояние реконструкции: ${error.message}`,
            "error"
        );
    }
}

async function deletePhoto(filename) {
    if (!window.confirm(`Удалить фотографию «${filename}»?`)) return;
    try {
        await requestJson(
            `/api/projects/${encodeURIComponent(projectId)}/images/${encodeURIComponent(filename)}`,
            { method: "DELETE" }
        );
        setMessage(document.getElementById("page-message"), "Фотография удалена.", "success");
        await loadProject();
    } catch (error) {
        setMessage(document.getElementById("page-message"), error.message, "error");
    }
}

document.getElementById("rename-form").addEventListener("submit", async event => {
    event.preventDefault();
    const button = document.getElementById("rename-button");
    if (button.disabled) return;
    button.disabled = true;
    try {
        const result = await requestJson(`/api/projects/${encodeURIComponent(projectId)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: document.getElementById("rename-project").value })
        });
        renderProject(result.project);
        setMessage(document.getElementById("rename-message"), "Название обновлено.", "success");
    } catch (error) {
        setMessage(document.getElementById("rename-message"), error.message, "error");
    } finally {
        button.disabled = Boolean(
            currentProject && currentProject.status === "processing"
        );
    }
});

document.getElementById("delete-project").addEventListener("click", async event => {
    if (!currentProject || !window.confirm(
        `Удалить проект «${currentProject.name}» и все его фотографии? Это действие нельзя отменить.`
    )) return;
    const button = event.currentTarget;
    button.disabled = true;
    try {
        await requestJson(`/api/projects/${encodeURIComponent(projectId)}`, {
            method: "DELETE"
        });
        window.location.assign("/#projects");
    } catch (error) {
        setMessage(document.getElementById("page-message"), error.message, "error");
        button.disabled = Boolean(
            currentProject && currentProject.status === "processing"
        );
    }
});

const addInput = document.getElementById("add-files");
const addButton = document.getElementById("add-button");
addInput.addEventListener("change", () => {
    const files = Array.from(addInput.files);
    const preview = document.getElementById("add-preview");
    preview.replaceChildren();
    if (files.length) {
        const count = document.createElement("div");
        count.className = "file-hint";
        count.textContent = `Выбрано фотографий: ${files.length}`;
        preview.appendChild(count);
        files.forEach(file => {
            const item = document.createElement("div");
            item.className = "file-item";
            item.textContent = `${file.name} — ${formatBytes(file.size)}`;
            preview.appendChild(item);
        });
    }
    setProjectProcessingControls(Boolean(
        currentProject && currentProject.status === "processing"
    ));
});

addButton.addEventListener("click", async () => {
    if (addButton.disabled || !addInput.files.length) return;
    const files = Array.from(addInput.files);
    const progress = document.getElementById("add-progress");
    const progressLabel = document.getElementById("add-progress-label");
    const message = document.getElementById("add-message");
    addButton.disabled = true;
    addInput.disabled = true;
    document.getElementById("delete-project").disabled = true;
    document.getElementById("rename-button").disabled = true;
    document.querySelectorAll(".photo-card .danger-button").forEach(button => {
        button.disabled = true;
    });
    document.getElementById("prepare-button").disabled = true;
    progress.hidden = false;
    progress.value = 0;
    setMessage(message, `Подготовка загрузки: ${files.length} фотографий...`, "uploading");
    try {
        const result = await uploadFiles(files, value => {
            progress.value = value;
            progressLabel.textContent = `Отправлено: ${value}%`;
        });
        setMessage(message, `Добавлено фотографий: ${result.added}. Всего: ${result.total}.`, "success");
        addInput.value = "";
        document.getElementById("add-preview").replaceChildren();
        await loadProject();
    } catch (error) {
        setMessage(message, error.message, "error");
    } finally {
        setProjectProcessingControls(Boolean(
            currentProject && currentProject.status === "processing"
        ));
        addInput.disabled = Boolean(
            currentProject && currentProject.status === "processing"
        );
        progress.hidden = true;
        progressLabel.textContent = "";
    }
});

document.getElementById("prepare-button").addEventListener("click", async event => {
    const button = event.currentTarget;
    const result = document.getElementById("preparation-result");
    button.disabled = true;
    result.textContent = "Проверка проекта...";
    try {
        const validation = await requestJson(
            `/api/projects/${encodeURIComponent(projectId)}/prepare`,
            { method: "POST" }
        );
        result.replaceChildren();
        const heading = document.createElement("strong");
        heading.textContent = validation.ready
            ? "Проект готов к передаче в модуль реконструкции."
            : "Проект пока не готов к реконструкции.";
        result.appendChild(heading);
        [["Ошибки", validation.errors], ["Предупреждения", validation.warnings]]
            .forEach(([title, entries]) => {
                if (!entries.length) return;
                const label = document.createElement("h3");
                label.textContent = title;
                const list = document.createElement("ul");
                entries.forEach(entry => {
                    const item = document.createElement("li");
                    item.textContent = entry;
                    list.appendChild(item);
                });
                result.append(label, list);
            });
        if (validation.ready && !validation.warnings.length) {
            const note = document.createElement("p");
            note.textContent = "Фотограмметрическая обработка не запускалась.";
            result.appendChild(note);
        }
    } catch (error) {
        result.textContent = error.message;
    } finally {
        button.disabled = Boolean(
            currentProject && currentProject.status === "processing"
        );
    }
});

document.getElementById("start-reconstruction").addEventListener("click", async event => {
    const button = event.currentTarget;
    if (button.disabled) return;
    button.disabled = true;
    setMessage(
        document.getElementById("reconstruction-status"),
        "Проверка проекта и постановка реконструкции в очередь...",
        "uploading"
    );
    try {
        await requestJson(
            `/api/projects/${encodeURIComponent(projectId)}/reconstruction`,
            { method: "POST" }
        );
        await refreshReconstructionStatus();
    } catch (error) {
        setMessage(
            document.getElementById("reconstruction-status"),
            error.message,
            "error"
        );
        setProjectProcessingControls(Boolean(
            currentProject && currentProject.status === "processing"
        ));
    }
});

document.getElementById("close-preview").addEventListener("click", () => {
    document.getElementById("photo-dialog").close();
});
document.getElementById("photo-dialog").addEventListener("click", event => {
    if (event.target === event.currentTarget) event.currentTarget.close();
});

window.addEventListener("pagehide", () => {
    if (reconstructionPoll !== null) {
        window.clearInterval(reconstructionPoll);
        reconstructionPoll = null;
    }
});

loadProject();
