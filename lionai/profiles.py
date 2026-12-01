"""Compact technology profiles used to guide planning and offline fallback."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectProfile:
    key: str
    label: str
    hints: tuple[str, ...]
    files: tuple[str, ...]


PROFILES = (
    ProjectProfile("game", "Game development project", ("unity", "unreal", "godot", "game engine", "game project", "بازی سازی", "بازی‌سازی"),
                   ("Assets/Scripts/Core/GameManager.cs", "Assets/Scripts/Player/PlayerController.cs",
                    "Assets/Scenes/.gitkeep", "Assets/Prefabs/.gitkeep", "Assets/Tests/EditMode/.gitkeep",
                    "Packages/manifest.json", "ProjectSettings/ProjectVersion.txt", "README.md", ".gitignore")),
    ProjectProfile("embedded", "Embedded firmware project", ("embedded", "firmware", "esp32", "arduino", "stm32", "microcontroller"),
                   ("src/main.c", "src/hal/gpio.c", "src/drivers/.gitkeep", "include/hal/gpio.h",
                    "tests/test_firmware.c", "CMakeLists.txt", "platformio.ini", "README.md", ".gitignore")),
    ProjectProfile("infrastructure", "Infrastructure and DevOps project", ("terraform", "kubernetes", "docker compose", "devops", "infrastructure as code", "helm chart"),
                   ("terraform/main.tf", "terraform/variables.tf", "terraform/outputs.tf",
                    "kubernetes/deployment.yaml", "kubernetes/service.yaml", "helm/Chart.yaml",
                    "environments/dev.tfvars.example", "README.md", ".gitignore")),
    ProjectProfile("desktop", "Desktop application", ("desktop app", "desktop application", "electron", "tauri", "qt widgets", "wpf", "winui"),
                   ("src/main", "src/core/.gitkeep", "src/ui/.gitkeep", "src/services/.gitkeep",
                    "tests/.gitkeep", "README.md", ".gitignore")),
    ProjectProfile("python", "Python application", ("python", "flask", "fastapi", "django", "پایتون", "جنگو"),
                   ("src/__init__.py", "src/main.py", "tests/conftest.py", "tests/test_main.py",
                    "pyproject.toml", "requirements.txt", "README.md", ".env.example", ".gitignore")),
    ProjectProfile("typescript-web", "TypeScript web application", ("typescript", "react", "vite", "next.js", "nextjs", "javascript", "node", "وب", "ری‌اکت"),
                   ("src/main.tsx", "src/App.tsx", "src/components/.gitkeep", "src/pages/.gitkeep",
                    "src/styles/globals.css", "public/.gitkeep", "tests/app.test.tsx",
                    "package.json", "tsconfig.json", "README.md", ".gitignore")),
    ProjectProfile("rust", "Rust application", ("rust", "cargo"),
                   ("src/main.rs", "src/lib.rs", "tests/integration.rs", "benches/.gitkeep",
                    "Cargo.toml", "README.md", ".gitignore")),
    ProjectProfile("go", "Go service", ("golang", " go ", "gin", "fiber"),
                   ("cmd/server/main.go", "internal/config/config.go", "internal/handler/handler.go",
                    "internal/service/service.go", "internal/repository/repository.go",
                    "internal/handler/handler_test.go", "go.mod", "README.md", ".gitignore")),
    ProjectProfile("java", "Java application", ("java", "spring", "maven", "gradle"),
                   ("src/main/java/.gitkeep", "src/main/resources/application.yml",
                    "src/test/java/.gitkeep", "pom.xml", "README.md", ".gitignore")),
    ProjectProfile("php", "PHP application", ("php", "laravel", "symfony", "composer"),
                   ("public/index.php", "src/.gitkeep", "routes/web.php", "tests/.gitkeep",
                    "composer.json", ".env.example", "README.md", ".gitignore")),
    ProjectProfile("cpp", "C or C++ application", ("c++", "cpp", "cmake", " c ", "c language"),
                   ("src/main.cpp", "include/.gitkeep", "tests/test_main.cpp", "CMakeLists.txt",
                    "README.md", ".gitignore")),
    ProjectProfile("dotnet", ".NET application", ("c#", "dotnet", ".net", "asp.net"),
                   ("src/App/Program.cs", "src/App/App.csproj", "tests/App.Tests/Tests.cs",
                    "tests/App.Tests/App.Tests.csproj", "README.md", ".gitignore")),
    ProjectProfile("mobile", "Mobile application", ("android", "kotlin", "swift", "ios", "flutter", "دستگاه همراه"),
                   ("app/src/main/.gitkeep", "app/src/test/.gitkeep", "assets/.gitkeep",
                    "README.md", ".gitignore")),
    ProjectProfile("data", "Data or machine-learning project", ("machine learning", "deep learning", "data science", "pytorch", "tensorflow", "dataset", "یادگیری ماشین"),
                   ("src/.gitkeep", "data/raw/.gitkeep", "data/processed/.gitkeep",
                    "notebooks/.gitkeep", "models/.gitkeep", "tests/test_pipeline.py",
                    "pyproject.toml", "README.md", ".gitignore")),
    ProjectProfile("generic", "General software project", (),
                   ("src/.gitkeep", "tests/.gitkeep", "docs/architecture.md",
                    "README.md", ".gitignore")),
)


def detect_profile(prompt: str) -> ProjectProfile:
    text = f" {prompt.casefold()} "
    # Specific product domains precede broad language/runtime matches.
    for profile in PROFILES:
        if profile.key == "generic":
            continue
        if any(hint.casefold() in text for hint in profile.hints):
            return profile
    return PROFILES[-1]
