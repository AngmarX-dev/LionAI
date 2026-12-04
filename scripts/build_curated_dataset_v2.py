"""Build a deterministic, task-aligned LionAI v2 scaffold dataset.

Unlike repository-description imports, each prompt explicitly states the capabilities
represented by its target tree. No source repositories or file contents are accessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "lionai/data/scratch/instruction_batch_curated_v2.jsonl"

# Each case describes requirements that are visibly represented by its target paths.
# Keep these compact and concrete: this corpus teaches scaffold planning, not prose.
CASES = (
    ("python-api", "Python REST API", (
        ("basic", "Build a Python REST API with user registration, login, CRUD endpoints, validation, and automated tests.",
         ("src/api/routes/users.py", "src/api/routes/auth.py", "src/api/schemas/user.py",
          "src/api/services/user_service.py", "src/api/repositories/user_repository.py",
          "src/core/config.py", "tests/test_users.py", "tests/test_auth.py", "pyproject.toml")),
        ("production", "Create a production Python API with JWT authentication, role-based access, PostgreSQL persistence, migrations, structured logging, and Docker deployment.",
         ("src/api/routes/users.py", "src/api/routes/auth.py", "src/api/middleware/auth.py",
          "src/api/schemas/user.py", "src/services/auth_service.py", "src/services/user_service.py",
          "src/repositories/user_repository.py", "src/db/session.py", "migrations/env.py",
          "tests/api/test_users.py", "tests/integration/test_auth.py", "Dockerfile", "docker-compose.yml",
          ".env.example", "pyproject.toml")),
        ("modular", "Design a modular Python backend for a booking platform with accounts, reservations, payments, notification services, repository interfaces, and unit tests.",
         ("src/modules/accounts/routes.py", "src/modules/accounts/service.py",
          "src/modules/reservations/routes.py", "src/modules/reservations/service.py",
          "src/modules/payments/gateway.py", "src/modules/notifications/email.py",
          "src/shared/database.py", "src/shared/settings.py", "tests/unit/test_reservations.py",
          "tests/unit/test_payments.py", "alembic/env.py", "pyproject.toml")),
    )),
    ("react-web", "React and TypeScript web application", (
        ("basic", "Build a React TypeScript task manager with dashboard pages, reusable components, API client, routing, and component tests.",
         ("src/app/App.tsx", "src/app/router.tsx", "src/pages/DashboardPage.tsx",
          "src/pages/TasksPage.tsx", "src/components/TaskCard.tsx", "src/components/TaskForm.tsx",
          "src/services/api.ts", "src/types/task.ts", "src/styles/global.css",
          "src/components/TaskCard.test.tsx", "package.json", "tsconfig.json", "vite.config.ts")),
        ("production", "Create a production React TypeScript storefront with product catalog, cart state, checkout pages, accessible UI components, and end-to-end tests.",
         ("src/app/App.tsx", "src/app/routes.tsx", "src/features/catalog/ProductGrid.tsx",
          "src/features/catalog/productApi.ts", "src/features/cart/CartProvider.tsx",
          "src/features/cart/cartReducer.ts", "src/features/checkout/CheckoutPage.tsx",
          "src/components/ui/Button.tsx", "src/components/ui/Dialog.tsx",
          "src/lib/http.ts", "src/types/product.ts", "tests/e2e/checkout.spec.ts",
          "playwright.config.ts", "package.json", "tsconfig.json")),
        ("modular", "Design a React TypeScript analytics portal with independently organized authentication, reporting, billing, shared UI, and state-management features.",
         ("src/app/App.tsx", "src/features/auth/LoginPage.tsx", "src/features/auth/authApi.ts",
          "src/features/reports/ReportPage.tsx", "src/features/reports/reportStore.ts",
          "src/features/billing/BillingPage.tsx", "src/features/billing/billingApi.ts",
          "src/shared/components/Navigation.tsx", "src/shared/hooks/useDebounce.ts",
          "src/shared/lib/httpClient.ts", "src/tests/reporting.test.tsx",
          "package.json", "tsconfig.json")),
    )),
    ("node-service", "Node.js TypeScript service", (
        ("basic", "Create a Node.js TypeScript REST service with health checks, customer endpoints, business logic, persistence, and tests.",
         ("src/server.ts", "src/routes/health.ts", "src/routes/customers.ts",
          "src/controllers/customerController.ts", "src/services/customerService.ts",
          "src/repositories/customerRepository.ts", "src/config/env.ts",
          "tests/customerService.test.ts", "package.json", "tsconfig.json")),
        ("production", "Build a production Node.js TypeScript API with access tokens, request validation, PostgreSQL, migrations, rate limiting, and Docker.",
         ("src/server.ts", "src/routes/authRoutes.ts", "src/routes/orderRoutes.ts",
          "src/middleware/validateRequest.ts", "src/middleware/rateLimit.ts",
          "src/modules/auth/authService.ts", "src/modules/orders/orderService.ts",
          "src/db/pool.ts", "src/db/migrations/001_initial.sql",
          "tests/integration/orders.test.ts", "Dockerfile", "compose.yaml",
          ".env.example", "package.json", "tsconfig.json")),
        ("modular", "Design a modular Node.js event-processing platform with separate ingestion, worker, notification, and shared observability packages.",
         ("apps/api/src/index.ts", "apps/worker/src/worker.ts",
          "packages/ingestion/src/ingest.ts", "packages/notifications/src/email.ts",
          "packages/shared/src/logger.ts", "packages/shared/src/contracts.ts",
          "packages/shared/src/config.ts", "tests/ingestion.test.ts",
          "package.json", "pnpm-workspace.yaml", "tsconfig.base.json")),
    )),
    ("rust-cli", "Rust command-line application", (
        ("basic", "Build a Rust CLI for organizing files with argument parsing, filesystem operations, configuration, and integration tests.",
         ("src/main.rs", "src/cli.rs", "src/organizer.rs", "src/config.rs",
          "tests/organizer_integration.rs", "Cargo.toml", "README.md")),
        ("production", "Create a robust Rust command-line backup tool with incremental snapshots, checksum verification, structured errors, and cross-platform tests.",
         ("src/main.rs", "src/cli/args.rs", "src/backup/snapshot.rs",
          "src/backup/incremental.rs", "src/verification/checksum.rs",
          "src/storage/filesystem.rs", "src/error.rs", "src/config.rs",
          "tests/snapshot_tests.rs", "tests/restore_tests.rs", "Cargo.toml",
          "rust-toolchain.toml", "README.md")),
        ("library", "Design a reusable Rust library for parsing configuration formats with a public API, format-specific parsers, examples, benchmarks, and tests.",
         ("src/lib.rs", "src/parser/mod.rs", "src/parser/json.rs",
          "src/parser/toml.rs", "src/error.rs", "examples/read_config.rs",
          "tests/parser_tests.rs", "benches/parse_bench.rs", "Cargo.toml", "README.md")),
    )),
    ("go-api", "Go HTTP service", (
        ("basic", "Create a Go HTTP API for inventory items with handlers, service logic, repository access, configuration, and tests.",
         ("cmd/api/main.go", "internal/handlers/items.go", "internal/services/inventory.go",
          "internal/repositories/inventory.go", "internal/config/config.go",
          "internal/handlers/items_test.go", "go.mod", "README.md")),
        ("production", "Build a production Go service with OAuth login, PostgreSQL, background jobs, metrics, health endpoints, and container deployment.",
         ("cmd/server/main.go", "internal/http/routes.go", "internal/http/middleware/auth.go",
          "internal/auth/oauth.go", "internal/orders/service.go",
          "internal/orders/postgres_repository.go", "internal/jobs/worker.go",
          "internal/observability/metrics.go", "internal/config/config.go",
          "migrations/001_init.sql", "tests/api_test.go", "Dockerfile", "go.mod")),
        ("modular", "Design a Go monorepo with a public API, asynchronous worker, shared domain contracts, and separate unit and integration tests.",
         ("cmd/api/main.go", "cmd/worker/main.go", "internal/domain/order.go",
          "internal/api/handler.go", "internal/worker/consumer.go",
          "pkg/contracts/events.go", "pkg/telemetry/metrics.go",
          "tests/unit/order_test.go", "tests/integration/worker_test.go",
          "go.mod", "Makefile")),
    )),
    ("java-service", "Java Spring Boot service", (
        ("basic", "Build a Spring Boot Java service for managing customers with REST controllers, service classes, JPA repositories, and tests.",
         ("src/main/java/com/example/customer/CustomerApplication.java",
          "src/main/java/com/example/customer/controller/CustomerController.java",
          "src/main/java/com/example/customer/service/CustomerService.java",
          "src/main/java/com/example/customer/repository/CustomerRepository.java",
          "src/main/java/com/example/customer/model/Customer.java",
          "src/test/java/com/example/customer/CustomerControllerTest.java",
          "src/main/resources/application.yml", "pom.xml")),
        ("production", "Create a production Spring Boot service with JWT security, PostgreSQL, Flyway migrations, validation, observability, and integration tests.",
         ("src/main/java/com/example/orders/OrdersApplication.java",
          "src/main/java/com/example/orders/security/JwtFilter.java",
          "src/main/java/com/example/orders/controller/OrderController.java",
          "src/main/java/com/example/orders/service/OrderService.java",
          "src/main/java/com/example/orders/repository/OrderRepository.java",
          "src/main/java/com/example/orders/domain/Order.java",
          "src/main/resources/application.yml", "src/main/resources/db/migration/V1__init.sql",
          "src/test/java/com/example/orders/OrderApiTest.java", "Dockerfile", "pom.xml")),
        ("modular", "Design a modular Java Spring application with separate catalog, checkout, payment, and notification packages plus contract tests.",
         ("src/main/java/com/example/store/catalog/CatalogController.java",
          "src/main/java/com/example/store/catalog/CatalogService.java",
          "src/main/java/com/example/store/checkout/CheckoutService.java",
          "src/main/java/com/example/store/payment/PaymentGateway.java",
          "src/main/java/com/example/store/notification/NotificationService.java",
          "src/main/java/com/example/store/shared/ApiExceptionHandler.java",
          "src/test/java/com/example/store/CheckoutContractTest.java",
          "src/main/resources/application.yml", "pom.xml")),
    )),
    ("php-app", "PHP web application", (
        ("basic", "Create a Laravel PHP application for a reading list with routes, controllers, models, database migrations, Blade views, and feature tests.",
         ("routes/web.php", "app/Http/Controllers/BookController.php",
          "app/Models/Book.php", "app/Services/ReadingListService.php",
          "database/migrations/2026_01_01_create_books_table.php",
          "resources/views/books/index.blade.php", "tests/Feature/BookTest.php",
          "composer.json", ".env.example")),
        ("production", "Build a production Laravel marketplace with seller accounts, product listings, orders, payment integration, queues, and API tests.",
         ("routes/api.php", "app/Http/Controllers/Api/ProductController.php",
          "app/Http/Controllers/Api/OrderController.php", "app/Models/Product.php",
          "app/Models/Order.php", "app/Services/PaymentService.php",
          "app/Jobs/SendOrderReceipt.php", "database/migrations/2026_01_01_create_products.php",
          "tests/Feature/CheckoutTest.php", "composer.json", ".env.example")),
        ("modular", "Design a Symfony PHP application with separate billing, customer, reporting, shared infrastructure, and integration tests.",
         ("src/Controller/BillingController.php", "src/Billing/BillingService.php",
          "src/Customer/CustomerRepository.php", "src/Reporting/ReportGenerator.php",
          "src/Infrastructure/MessageBus.php", "config/routes.yaml",
          "tests/Integration/BillingFlowTest.php", "composer.json", "symfony.lock")),
    )),
    ("cpp-app", "C++ application", (
        ("basic", "Build a modern C++ command-line data converter with parsing, transformation, output formatting, and unit tests.",
         ("src/main.cpp", "src/parser.cpp", "include/parser.hpp",
          "src/transformer.cpp", "include/transformer.hpp", "src/writer.cpp",
          "tests/parser_test.cpp", "CMakeLists.txt", "README.md")),
        ("production", "Create a cross-platform C++ desktop core with asynchronous tasks, logging, configuration, platform adapters, and tests.",
         ("src/main.cpp", "src/core/task_scheduler.cpp", "include/core/task_scheduler.hpp",
          "src/platform/windows_adapter.cpp", "src/platform/linux_adapter.cpp",
          "src/logging/logger.cpp", "src/config/settings.cpp",
          "tests/task_scheduler_test.cpp", "CMakeLists.txt", "CMakePresets.json")),
        ("library", "Design a reusable C++ image-processing library with public headers, algorithms, examples, benchmarks, and tests.",
         ("src/image.cpp", "include/lion/image.hpp", "src/filters/blur.cpp",
          "src/filters/resize.cpp", "examples/convert_image.cpp",
          "tests/image_test.cpp", "benchmarks/filter_benchmark.cpp",
          "CMakeLists.txt", "README.md")),
    )),
    ("unity-game", "Unity game project", (
        ("basic", "Create a Unity 3D puzzle game with player movement, level management, reusable prefabs, scenes, and edit-mode tests.",
         ("Assets/Scripts/Player/PlayerController.cs", "Assets/Scripts/Levels/LevelManager.cs",
          "Assets/Scripts/Core/GameBootstrap.cs", "Assets/Scenes/MainMenu.unity",
          "Assets/Scenes/Level01.unity", "Assets/Prefabs/Player.prefab",
          "Assets/Tests/EditMode/LevelManagerTests.cs", "Packages/manifest.json",
          "ProjectSettings/ProjectVersion.txt")),
        ("production", "Build a Unity multiplayer game with networking, matchmaking, player state, UI screens, addressable assets, and play-mode tests.",
         ("Assets/Scripts/Networking/NetworkBootstrap.cs",
          "Assets/Scripts/Networking/MatchmakingService.cs",
          "Assets/Scripts/Gameplay/PlayerState.cs", "Assets/Scripts/UI/LobbyController.cs",
          "Assets/Scenes/Lobby.unity", "Assets/Scenes/Game.unity",
          "Assets/AddressableAssetsData/AddressableAssetSettings.asset",
          "Assets/Tests/PlayMode/MatchFlowTests.cs", "Packages/manifest.json",
          "ProjectSettings/ProjectVersion.txt")),
        ("modular", "Design a Unity simulation with separate vehicle, physics, environment, telemetry, and editor tooling modules.",
         ("Assets/Scripts/Vehicles/VehicleController.cs", "Assets/Scripts/Physics/PhysicsProfile.cs",
          "Assets/Scripts/Environment/WeatherSystem.cs", "Assets/Scripts/Telemetry/TelemetryRecorder.cs",
          "Assets/Editor/VehicleSetupTool.cs", "Assets/Scenes/Simulation.unity",
          "Assets/Tests/EditMode/VehicleTests.cs", "Packages/manifest.json",
          "ProjectSettings/ProjectVersion.txt")),
    )),
    ("embedded", "Embedded firmware", (
        ("basic", "Build an ESP32 sensor firmware project with GPIO drivers, sensor sampling, serial diagnostics, and hardware-independent tests.",
         ("src/main.c", "src/drivers/gpio.c", "include/drivers/gpio.h",
          "src/sensors/temperature.c", "include/sensors/temperature.h",
          "src/diagnostics/serial_log.c", "tests/test_temperature.c",
          "platformio.ini", "CMakeLists.txt")),
        ("production", "Create an STM32 firmware repository with a bootloader interface, peripheral drivers, fault handling, telemetry, and host-side tests.",
         ("firmware/main.c", "firmware/boot/boot_interface.c",
          "firmware/drivers/uart.c", "firmware/drivers/spi.c",
          "firmware/diagnostics/fault_handler.c", "firmware/telemetry/telemetry.c",
          "include/board_config.h", "tests/host/test_fault_handler.c",
          "CMakeLists.txt", "README.md")),
        ("modular", "Design portable embedded firmware with hardware abstraction, communication protocol, device state machine, board support, and tests.",
         ("src/main.c", "src/hal/hal_gpio.c", "src/hal/hal_uart.c",
          "src/protocol/message_codec.c", "src/device/state_machine.c",
          "boards/esp32/board_config.h", "boards/stm32/board_config.h",
          "tests/test_state_machine.c", "CMakeLists.txt")),
    )),
    ("ml-pipeline", "Machine learning pipeline", (
        ("basic", "Create a Python machine learning project with dataset loading, preprocessing, model training, evaluation metrics, and tests.",
         ("src/data/load_dataset.py", "src/data/preprocess.py", "src/models/classifier.py",
          "src/training/train.py", "src/evaluation/metrics.py",
          "tests/test_preprocessing.py", "tests/test_metrics.py",
          "configs/default.yaml", "pyproject.toml")),
        ("production", "Build a reproducible ML pipeline with data validation, experiment tracking, model registry, batch inference, and containerized jobs.",
         ("src/data/validate.py", "src/data/transform.py", "src/features/build_features.py",
          "src/training/train.py", "src/training/experiment_tracker.py",
          "src/registry/model_registry.py", "src/inference/batch_predict.py",
          "pipelines/training_pipeline.py", "tests/test_data_contracts.py",
          "configs/production.yaml", "Dockerfile", "pyproject.toml")),
        ("modular", "Design a machine learning monorepo with a shared feature library, training service, inference API, and evaluation package.",
         ("packages/features/src/feature_builder.py", "apps/trainer/src/train.py",
          "apps/inference/src/api.py", "apps/inference/src/predictor.py",
          "packages/evaluation/src/metrics.py", "configs/model.yaml",
          "tests/test_feature_contract.py", "pyproject.toml", "Makefile")),
    )),
    ("infra", "Infrastructure automation", (
        ("basic", "Create an infrastructure-as-code project with Terraform networking, compute resources, variables, outputs, and validation.",
         ("terraform/main.tf", "terraform/network.tf", "terraform/compute.tf",
          "terraform/variables.tf", "terraform/outputs.tf", "terraform/versions.tf",
          "environments/dev.tfvars.example", "tests/terraform_validate.sh",
          "README.md", ".gitignore")),
        ("production", "Build a Kubernetes deployment repository with Helm charts, environment overlays, ingress, secrets templates, and CI validation.",
         ("charts/service/Chart.yaml", "charts/service/values.yaml",
          "charts/service/templates/deployment.yaml", "charts/service/templates/service.yaml",
          "charts/service/templates/ingress.yaml", "environments/dev/kustomization.yaml",
          "environments/prod/kustomization.yaml", ".github/workflows/validate.yml",
          "scripts/validate_manifests.sh", "README.md")),
        ("modular", "Design a cloud platform repository with reusable Terraform modules, Kubernetes workloads, policy checks, and deployment automation.",
         ("modules/network/main.tf", "modules/compute/main.tf",
          "clusters/dev/kustomization.yaml", "clusters/prod/kustomization.yaml",
          "policies/require_labels.rego", "scripts/plan_all.sh",
          ".github/workflows/deploy.yml", "tests/policy_test.rego",
          "README.md", ".gitignore")),
    )),
    ("mobile", "Mobile application", (
        ("basic", "Build a Flutter mobile app with login, profile screens, API integration, shared widgets, and widget tests.",
         ("lib/main.dart", "lib/app/router.dart", "lib/features/auth/login_page.dart",
          "lib/features/profile/profile_page.dart", "lib/services/api_client.dart",
          "lib/widgets/primary_button.dart", "test/features/auth/login_test.dart",
          "pubspec.yaml", "analysis_options.yaml")),
        ("production", "Create an Android Kotlin app with offline caching, repository pattern, navigation, dependency injection, and instrumentation tests.",
         ("app/src/main/java/com/example/app/MainActivity.kt",
          "app/src/main/java/com/example/app/navigation/AppNavigation.kt",
          "app/src/main/java/com/example/app/data/OfflineCache.kt",
          "app/src/main/java/com/example/app/data/UserRepository.kt",
          "app/src/main/java/com/example/app/ui/profile/ProfileScreen.kt",
          "app/src/androidTest/java/com/example/app/OfflineFlowTest.kt",
          "app/src/main/AndroidManifest.xml", "app/build.gradle.kts",
          "build.gradle.kts", "settings.gradle.kts")),
        ("modular", "Design a Swift iOS app with separate authentication, catalog, checkout, networking, reusable UI components, and unit tests.",
         ("App/App.swift", "Features/Auth/LoginView.swift",
          "Features/Catalog/CatalogView.swift", "Features/Checkout/CheckoutViewModel.swift",
          "Core/Networking/APIClient.swift", "Core/DesignSystem/PrimaryButton.swift",
          "Tests/AuthFlowTests.swift", "Package.swift")),
    )),
)


def _tree(paths: Iterable[str]) -> list[dict[str, str]]:
    kinds: dict[str, str] = {}
    for path in paths:
        kinds[path] = "file"
        parent = path.rpartition("/")[0]
        while parent:
            kinds.setdefault(parent, "directory")
            parent = parent.rpartition("/")[0]
    return [{"path": path, "kind": kinds[path]}
            for path in sorted(kinds, key=lambda value: (value.count("/"), value.casefold()))]


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")


def build_records() -> list[dict]:
    records = []
    phrasings = (
        lambda label, prompt: f"Create a {label}: {prompt}",
        lambda label, prompt: f"Build a {label} with this scope: {prompt}",
        lambda label, prompt: f"Design the repository structure for a {label}. Requirements: {prompt}",
        lambda label, prompt: f"Generate a maintainable starter tree for a {label}. The project must: {prompt}",
    )
    for profile, label, variants in CASES:
        for variant, prompt, paths in variants:
            source = f"lionai-curated-v2/{profile}/{variant}"
            name = f"{_slug(profile)}-{variant}"
            files = _tree(paths)
            for phrasing_index, make_prompt in enumerate(phrasings):
                record_id = "curated-v2-" + hashlib.sha256(
                    f"{source}/phrasing-{phrasing_index}".encode("utf-8")
                ).hexdigest()[:16]
                records.append({
                    "id": record_id,
                    "domain": "repository-structure",
                    "language": profile,
                    "source_group": source,
                    "source_repository": source,
                    "input": make_prompt(label, prompt),
                    "expected_output": {
                        "project_name": name,
                        "summary": f"A {variant} {label.lower()} with the requested modules, configuration, and tests.",
                        "files": files,
                    },
                    "metadata": {
                        "source": "lionai-curated-v2",
                        "profile": profile,
                        "variant": variant,
                        "phrasing": phrasing_index,
                        "task_aligned": True,
                    },
                })
    return records


def write_dataset(output: Path = DEFAULT_OUTPUT) -> dict:
    records = build_records()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                      for row in records)
    output.write_text(payload, encoding="utf-8")
    return {
        "output": str(output),
        "records": len(records),
        "profiles": len(CASES),
        "variants_per_profile": 3,\n        "prompt_paraphrases_per_tree": 4,
        "total_tree_entries": sum(len(row["expected_output"]["files"]) for row in records),
        "task_aligned": all(row["metadata"]["task_aligned"] for row in records),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(write_dataset(args.output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
