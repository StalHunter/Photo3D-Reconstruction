const statusNames = {
    waiting: "Ожидает подготовки",
    processing: "Обрабатывается",
    completed: "Завершён",
    error: "Ошибка обработки"
};

function formatBytes(bytes) {
    if (bytes === null || bytes === undefined) return "Недоступно";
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

function getErrorMessage(data, status, fallback) {
    if (typeof data.detail === "string") return data.detail;
    if (status === 413) return "Файл слишком большой. Максимальный размер — 50 МБ.";
    if (status === 422) return "Проверьте данные формы и выберите фотографии.";
    return `${fallback} (HTTP ${status})`;
}

function uploadForm(url, formData, onProgress) {
    return new Promise((resolve, reject) => {
        const request = new XMLHttpRequest();
        request.open("POST", url);
        request.upload.addEventListener("progress", event => {
            if (event.lengthComputable) {
                onProgress(Math.round((event.loaded / event.total) * 100));
            }
        });
        request.addEventListener("load", () => {
            let data = {};
            try {
                data = JSON.parse(request.responseText);
            } catch {
                reject(new Error("Сервер вернул некорректный ответ."));
                return;
            }
            if (request.status < 200 || request.status >= 300) {
                reject(new Error(getErrorMessage(data, request.status, "Ошибка загрузки")));
                return;
            }
            resolve(data);
        });
        request.addEventListener("error", () => {
            reject(new Error("Не удалось связаться с сервером. Проверьте подключение."));
        });
        request.addEventListener("abort", () => {
            reject(new Error("Загрузка отменена."));
        });
        request.send(formData);
    });
}

async function requestJson(url, options = {}) {
    const response = await fetch(url, options);
    let data = {};
    try {
        data = await response.json();
    } catch {
        throw new Error("Сервер вернул некорректный ответ.");
    }
    if (!response.ok) {
        throw new Error(getErrorMessage(data, response.status, "Ошибка запроса"));
    }
    return data;
}

function renderSelectedFiles(container, files) {
    container.replaceChildren();
    if (!files.length) return;

    const count = document.createElement("div");
    count.className = "file-hint";
    count.textContent = `Выбрано фотографий: ${files.length}`;
    container.appendChild(count);

    files.forEach(file => {
        const item = document.createElement("div");
        item.className = "file-item";
        item.textContent = `${file.name} — ${formatBytes(file.size)}`;
        container.appendChild(item);
    });
}

async function refreshStatistics() {
    const status = document.getElementById("server-status");
    const label = document.getElementById("server-status-label");
    const sidebarStatus = document.getElementById("sidebar-server-status");

    try {
        const stats = await requestJson("/api/stats");
        status.classList.remove("offline");
        label.textContent = "В СЕТИ";
        sidebarStatus.textContent = "Сервер активен";
        document.getElementById("project-count").textContent = stats.project_count;
        document.getElementById("photo-count").textContent = stats.image_count;
        document.getElementById("storage-used").textContent =
            formatBytes(stats.storage_bytes);
        document.getElementById("disk-free").textContent =
            formatBytes(stats.available_disk_bytes);
        document.getElementById("processing-count").textContent =
            stats.processing_project_count;
    } catch (error) {
        status.classList.add("offline");
        label.textContent = "НЕТ СВЯЗИ";
        sidebarStatus.textContent = "Сервер недоступен";
        ["project-count", "photo-count", "storage-used", "disk-free", "processing-count"]
            .forEach(id => {
                document.getElementById(id).textContent = "—";
            });
    }
}

function createProjectCard(project) {
    const card = document.createElement("article");
    card.className = "project-card";

    const heading = document.createElement("div");
    heading.className = "project-heading";
    const title = document.createElement("h3");
    title.textContent = project.name;
    const status = document.createElement("span");
    status.className = "project-status";
    status.textContent = statusNames[project.status] || "Неизвестный статус";
    heading.append(title, status);

    const info = document.createElement("p");
    info.className = "project-info";
    info.textContent = `Фотографий: ${project.image_count}`;
    const date = document.createElement("p");
    date.className = "project-date";
    date.textContent = `Создан: ${new Date(project.created_at).toLocaleString("ru-RU")}`;

    const actions = document.createElement("div");
    actions.className = "project-actions";
    const detailsLink = document.createElement("a");
    detailsLink.className = "secondary-button";
    detailsLink.href = `/projects/${encodeURIComponent(project.id)}`;
    detailsLink.textContent = "Открыть проект";
    actions.appendChild(detailsLink);

    const selectButton = document.createElement("button");
    selectButton.type = "button";
    selectButton.className = "secondary-button";
    selectButton.textContent = "Добавить фотографии";
    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.accept = "image/*";
    fileInput.multiple = true;
    fileInput.hidden = true;
    selectButton.addEventListener("click", () => fileInput.click());

    const selection = document.createElement("div");
    selection.className = "selected-files";
    const uploadButton = document.createElement("button");
    uploadButton.type = "button";
    uploadButton.className = "primary-button";
    uploadButton.textContent = "Загрузить выбранные";
    uploadButton.hidden = true;
    const progress = document.createElement("progress");
    progress.className = "upload-progress";
    progress.max = 100;
    progress.value = 0;
    progress.hidden = true;
    const progressLabel = document.createElement("div");
    progressLabel.className = "file-hint";
    const message = document.createElement("div");
    message.className = "message";
    message.setAttribute("role", "status");
    message.setAttribute("aria-live", "polite");

    fileInput.addEventListener("change", () => {
        const files = Array.from(fileInput.files);
        renderSelectedFiles(selection, files);
        uploadButton.hidden = files.length === 0;
        message.textContent = "";
    });

    uploadButton.addEventListener("click", async () => {
        if (uploadButton.disabled || !fileInput.files.length) return;
        const formData = new FormData();
        Array.from(fileInput.files).forEach(file => formData.append("files", file));
        uploadButton.disabled = true;
        selectButton.disabled = true;
        fileInput.disabled = true;
        progress.hidden = false;
        progress.value = 0;
        progressLabel.textContent = "Подготовка загрузки...";
        message.textContent = "";

        try {
            const result = await uploadForm(
                `/api/projects/${encodeURIComponent(project.id)}/images`,
                formData,
                value => {
                    progress.value = value;
                    progressLabel.textContent = `Отправлено: ${value}%`;
                }
            );
            message.textContent =
                `Добавлено фотографий: ${result.added}. Всего: ${result.total}.`;
            message.className = "message success";
            info.textContent = `Фотографий: ${result.total}`;
            status.textContent = "Ожидает подготовки";
            fileInput.value = "";
            renderSelectedFiles(selection, []);
            uploadButton.hidden = true;
            await refreshStatistics();
        } catch (error) {
            message.textContent = error.message;
            message.className = "message error";
        } finally {
            uploadButton.disabled = false;
            selectButton.disabled = false;
            fileInput.disabled = false;
            progress.hidden = true;
            progressLabel.textContent = "";
        }
    });

    const resultBox = document.createElement("div");
    resultBox.className = "project-upload";
    resultBox.append(selectButton, fileInput, selection, uploadButton, progress, progressLabel, message);
    card.append(heading, info, date, actions, resultBox);
    return card;
}

async function loadProjects() {
    const list = document.getElementById("projects-list");
    list.textContent = "Загрузка проектов...";
    try {
        const data = await requestJson("/api/projects");
        list.replaceChildren();
        if (!data.projects.length) {
            const empty = document.createElement("div");
            empty.className = "empty-state";
            const title = document.createElement("h3");
            title.textContent = "Пока нет проектов";
            const description = document.createElement("p");
            description.textContent = "Создайте первый проект, загрузив фотографии объекта.";
            empty.append(title, description);
            list.appendChild(empty);
            return;
        }
        data.projects.forEach(project => list.appendChild(createProjectCard(project)));
    } catch (error) {
        list.textContent = `Не удалось загрузить проекты: ${error.message}`;
    }
}

const createForm = document.getElementById("create-form");
const createInput = document.getElementById("initial-files");
const createPreview = document.getElementById("initial-preview");
const createButton = document.getElementById("create-button");
const createMessage = document.getElementById("create-message");
const createProgress = document.getElementById("create-progress");
const createProgressLabel = document.getElementById("create-progress-label");

createInput.addEventListener("change", () => {
    renderSelectedFiles(createPreview, Array.from(createInput.files));
});

createForm.addEventListener("submit", async event => {
    event.preventDefault();
    if (createButton.disabled) return;
    const name = document.getElementById("project-name").value.trim();
    const files = Array.from(createInput.files);
    if (!name || !files.length) {
        createMessage.textContent = "Укажите название проекта и выберите фотографии.";
        createMessage.className = "message error";
        return;
    }

    const formData = new FormData();
    formData.append("name", name);
    files.forEach(file => formData.append("files", file));
    createButton.disabled = true;
    createInput.disabled = true;
    document.getElementById("project-name").disabled = true;
    createMessage.textContent = `Подготовка загрузки: ${files.length} фотографий...`;
    createMessage.className = "message uploading";
    createProgress.hidden = false;
    createProgress.value = 0;

    try {
        const result = await uploadForm("/api/projects", formData, value => {
            createProgress.value = value;
            createProgressLabel.textContent = `Отправлено: ${value}%`;
        });
        createMessage.textContent =
            `Проект создан. Загружено фотографий: ${result.project.image_count}.`;
        createMessage.className = "message success";
        createForm.reset();
        renderSelectedFiles(createPreview, []);
        await loadProjects();
        await refreshStatistics();
    } catch (error) {
        createMessage.textContent = error.message;
        createMessage.className = "message error";
    } finally {
        createButton.disabled = false;
        createInput.disabled = false;
        document.getElementById("project-name").disabled = false;
        createProgress.hidden = true;
        createProgressLabel.textContent = "";
    }
});

document.getElementById("refresh-projects").addEventListener("click", async () => {
    await loadProjects();
    await refreshStatistics();
});

loadProjects();
refreshStatistics();
window.setInterval(refreshStatistics, 15000);
