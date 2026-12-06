# Компьютерная графика — лабораторные работы №1–4

Я. М. Касаева, М8О-309БВ-24. Вариант 7 — тор.
Каждая лабораторная представляет собой самостоятельный проект на C++20,
Vulkan, GLFW и ImGui.

| Папка | Содержание |
| --- | --- |
| lab1 | Геометрия тора, преобразования, проекции, анимация и два набора дескрипторов |
| lab2 | Камера, Блинн–Фонг, направленный свет, точечные источники и прожекторы |
| lab3 | PNG-текстуры, карты цвета, блика и свечения, анимированные UV |
| lab4 | Пол, Dynamic Rendering, тени солнца и каждого прожектора |
| reports | Общий отчёт в PDF и редактируемый DOCX |

## Сборка на macOS

Установите инструменты разработчика Apple, CMake и Vulkan SDK.
Четвёртой работе нужен Vulkan 1.3 с Dynamic Rendering.
На macOS Vulkan использует MoltenVK из SDK.

```bash
git clone https://github.com/YanaKasaeva/CG-labs.git
cd CG-labs
source "$HOME/VulkanSDK/1.4.321.0/setup-env.sh"
cd lab4
cmake --preset macos-debug
cmake --build build-macos-debug --parallel 4
./build-macos-debug/cg-lab4
```


| Лабораторная | Команда запуска из её папки |
| --- | --- |
| 1 | ./build-macos-debug/vulkan-starter-app |
| 2 | ./build-macos-debug/cg-lab2 |
| 3 | ./build-macos-debug/cg-lab3 |
| 4 | ./build-macos-debug/cg-lab4 |


## Отчёт

В папке reports находится один общий отчёт по всем четырём работам,
с методами решения, скриншотами и выводами.

## Основа и зависимости

Стартовый проект преподавателя — https://github.com/vladeemerr/vulkan-starter-app.
