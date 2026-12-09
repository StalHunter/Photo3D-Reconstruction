import * as THREE from "/static/vendor/three/three.module.js";
import { OrbitControls } from "/static/vendor/three/examples/jsm/controls/OrbitControls.js?v=2";
import { PLYLoader } from "/static/vendor/three/examples/jsm/loaders/PLYLoader.js?v=2";

const container = document.getElementById("model-viewer");
const loading = document.getElementById("model-loading");
const errorMessage = document.getElementById("model-error");
const emptyMessage = document.getElementById("model-empty");
const projectId = window.location.pathname.split("/").filter(Boolean).pop();
let viewerInitialized = false;
let viewerCleanup = null;

function showError(message) {
    loading.hidden = true;
    emptyMessage.hidden = true;
    errorMessage.textContent = `Не удалось загрузить 3D-модель: ${message}`;
    errorMessage.hidden = false;
}

function showUnavailable(status) {
    loading.hidden = true;
    errorMessage.hidden = true;
    container.classList.add("model-unavailable");
    if (status.status === "processing") {
        emptyMessage.textContent = "Реконструкция выполняется. Модель появится после её завершения.";
    } else if (status.status === "error") {
        emptyMessage.textContent = status.processing_error
            ? `Реконструкция завершилась с ошибкой: ${status.processing_error}`
            : "Реконструкция завершилась с ошибкой.";
    } else {
        emptyMessage.textContent = "3D-модель пока не создана. Запустите реконструкцию проекта.";
    }
    emptyMessage.hidden = false;
}

function initializeViewer() {
    if (viewerInitialized) return;
    viewerInitialized = true;
    emptyMessage.hidden = true;
    errorMessage.hidden = true;
    container.classList.remove("model-unavailable");
    loading.textContent = "Загрузка 3D-модели...";
    loading.hidden = false;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0d1119);
    let renderer;
    let controls;
    let geometry;
    let material;
    let resizeObserver;
    let viewRadius = 0;

try {
    renderer = new THREE.WebGLRenderer({ antialias: true });
} catch {
    showError("браузер не поддерживает WebGL.");
}

if (renderer) {
    const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xffffff, 0x536078, 2));
    const keyLight = new THREE.DirectionalLight(0xffffff, 2.5);
    keyLight.position.set(1, 2, 3);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xffffff, 1);
    fillLight.position.set(-2, -1, -2);
    scene.add(fillLight);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, 0);
    controls.addEventListener("change", render);

    function render() {
        renderer.render(scene, camera);
    }

    function resize() {
        const width = container.clientWidth;
        const height = container.clientHeight;
        if (!width || !height) return;

        renderer.setSize(width, height, false);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();

        if (geometry && viewRadius) {
            const verticalFov = THREE.MathUtils.degToRad(camera.fov);
            const horizontalFov = 2 * Math.atan(
                Math.tan(verticalFov / 2) * camera.aspect
            );
            const limitingFov = Math.min(verticalFov, horizontalFov);
            const requiredDistance = viewRadius / Math.sin(limitingFov / 2) * 1.25;
            const direction = camera.position.clone().sub(controls.target).normalize();
            if (camera.position.distanceTo(controls.target) < requiredDistance) {
                camera.position.copy(controls.target).addScaledVector(
                    direction,
                    requiredDistance
                );
            }
            camera.far = Math.max(
                requiredDistance + geometry.boundingSphere.radius * 10,
                1000
            );
            camera.updateProjectionMatrix();
        }

        render();
    }

    if (typeof ResizeObserver !== "undefined") {
        resizeObserver = new ResizeObserver(resize);
        resizeObserver.observe(container);
    } else {
        window.addEventListener("resize", resize);
    }
    resize();

    const modelUrl =
        `/api/projects/${encodeURIComponent(projectId)}/model?v=${Date.now()}`;
    new PLYLoader().load(
        modelUrl,
        loadedGeometry => {
            const positions = loadedGeometry.getAttribute("position");
            if (!positions || positions.count === 0) {
                loadedGeometry.dispose();
                showError("в файле нет вершин модели.");
                return;
            }

            const sampleStep = Math.max(1, Math.floor(positions.count / 10000));
            const samples = [[], [], []];
            for (let i = 0; i < positions.count; i += sampleStep) {
                const x = positions.getX(i);
                const y = positions.getY(i);
                const z = positions.getZ(i);
                if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
                    samples[0].push(x);
                    samples[1].push(y);
                    samples[2].push(z);
                }
            }
            if (!samples[0].length) {
                loadedGeometry.dispose();
                showError("в файле нет корректных координат вершин.");
                return;
            }

            const boundsMin = [];
            const boundsMax = [];
            for (const axisSamples of samples) {
                axisSamples.sort((a, b) => a - b);
                boundsMin.push(axisSamples[Math.floor((axisSamples.length - 1) * 0.01)]);
                boundsMax.push(axisSamples[Math.ceil((axisSamples.length - 1) * 0.99)]);
            }
            const center = new THREE.Vector3(
                (boundsMin[0] + boundsMax[0]) / 2,
                (boundsMin[1] + boundsMax[1]) / 2,
                (boundsMin[2] + boundsMax[2]) / 2
            );
            viewRadius = Math.hypot(
                boundsMax[0] - boundsMin[0],
                boundsMax[1] - boundsMin[1],
                boundsMax[2] - boundsMin[2]
            ) / 2;
            if (!Number.isFinite(viewRadius) || viewRadius <= 0) {
                loadedGeometry.dispose();
                showError("в файле нет корректной геометрии.");
                return;
            }

            loadedGeometry.computeBoundingBox();
            loadedGeometry.translate(-center.x, -center.y, -center.z);
            loadedGeometry.computeBoundingSphere();
            if (!loadedGeometry.getAttribute("normal")) {
                loadedGeometry.computeVertexNormals();
            }

            const hasVertexColors = Boolean(loadedGeometry.getAttribute("color"));
            geometry = loadedGeometry;
            material = new THREE.MeshStandardMaterial({
                color: 0xffffff,
                vertexColors: hasVertexColors,
                roughness: 0.8,
                side: THREE.DoubleSide
            });
            scene.add(new THREE.Mesh(geometry, material));

            const verticalFov = THREE.MathUtils.degToRad(camera.fov);
            const horizontalFov = 2 * Math.atan(
                Math.tan(verticalFov / 2) * camera.aspect
            );
            const limitingFov = Math.min(verticalFov, horizontalFov);
            const distance = viewRadius / Math.sin(limitingFov / 2) * 1.25;
            camera.position.set(distance, distance * 0.7, distance);
            camera.lookAt(controls.target);
            camera.near = Math.max(viewRadius / 1000, 0.001);
            camera.far = Math.max(
                distance + geometry.boundingSphere.radius * 10,
                1000
            );
            camera.updateProjectionMatrix();
            controls.update();

            loading.hidden = true;
            render();
        },
        event => {
            if (event.lengthComputable && event.total > 0) {
                loading.textContent =
                    `Загрузка 3D-модели: ${Math.round(event.loaded / event.total * 100)}%`;
            }
        },
        loadError => {
            const detail = loadError instanceof Error
                ? `${loadError.message} `
                : "";
            showError(
                `${detail}Файл модели отсутствует или недоступен: ${modelUrl}`
            );
        }
    );

    viewerCleanup = () => {
        window.removeEventListener("pagehide", viewerCleanup);
        viewerInitialized = false;
        if (resizeObserver) resizeObserver.disconnect();
        else window.removeEventListener("resize", resize);
        controls.removeEventListener("change", render);
        controls.dispose();
        if (geometry) geometry.dispose();
        if (material) material.dispose();
        renderer.dispose();
        renderer.domElement.remove();
    };
    window.addEventListener("pagehide", viewerCleanup);
}
}

async function loadProjectModel() {
    try {
        const response = await fetch(
            `/api/projects/${encodeURIComponent(projectId)}/reconstruction`
        );
        let status;
        try {
            status = await response.json();
        } catch {
            throw new Error("Сервер вернул некорректный статус реконструкции.");
        }
        if (!response.ok) {
            throw new Error(
                typeof status.detail === "string"
                    ? status.detail
                    : `Ошибка запроса (HTTP ${response.status}).`
            );
        }
        if (status.model_available) initializeViewer();
        else showUnavailable(status);
    } catch (error) {
        showError(error.message);
    }
}

window.addEventListener("reconstruction-status", event => {
    if (!event.detail) return;
    if (event.detail.model_available) {
        initializeViewer();
        return;
    }
    if (viewerInitialized && viewerCleanup) {
        viewerCleanup();
        viewerCleanup = null;
    }
    showUnavailable(event.detail);
});

loadProjectModel();
