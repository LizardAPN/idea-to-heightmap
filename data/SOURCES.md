# Источники и лицензия данных

Проверка источников и реальное скачивание пилота: **30 ноября 2026**.

## Используемый источник

**Copernicus GLO-30 Public, AWS COG distribution, release 2021.** Это конкретный фиксированный источник, не заявление об использовании последнего релиза Copernicus.

- Реестр и доступ без аккаунта: https://registry.opendata.aws/copernicus-dem/
- Описание преобразования исходного продукта в COG: https://copernicus-dem-30m.s3.amazonaws.com/readme.html
- Официальное описание DSM, доступа, релизов и атрибуции: https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM
- Публичная лицензия WorldDEM-30: https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf
- Вертикальная система EGM2008: https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM.html

Это собственная лицензия Copernicus; **не CC0**. Для оригинальных данных и производных результатов действует обязательная атрибуция из статьи 6. Условия не дают права называть Copernicus/ESA одобрившими проект. Не распространяйте условия GLO-30 на отдельный продукт EEA-10.

### Attribution for source data — исходные GeoTIFF

Для файлов в `data/raw/copdem30_pilot/` применяется уведомление статьи 6(a):

© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

### Attribution for derived data — перепроекция, патчи и изображения анализа

Для результатов в `data/processed/copdem30_pilot/` и визуализаций в `reports/data_pilot/` применяется уведомление статьи 6(b):

produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

### Ответственность и последующее распространение

Уведомление статьи 6(c), в разрешённом лицензией переводе:

> Организации, на которые законом или в порядке делегирования возложена ответственность за программу Copernicus, не несут никакой ответственности за какое-либо использование Copernicus WorldDEM-30.

Эти данные предоставляются на условиях [приложенной лицензии Copernicus WorldDEM-30](licenses/License-COPDEM-30.pdf). Получатель должен соблюдать её условия; предоставление данных не передаёт исключительных прав на исходный продукт. При дальнейшей передаче исходных или изменённых данных сохраните соответствующие уведомления об источнике и ответственности, доведите условия до следующих получателей и обеспечьте соблюдение ими обязательств статьи 6. Нельзя создавать впечатление, что поставщик, лицензиар, ESA, ЕС или организации программы Copernicus официально одобрили этот проект — статья 6(d–e).

В архивы с исходными данными, патчами или результатами анализа следует включать этот `SOURCES.md` и каталог `licenses/`, сохраняя работоспособность относительной ссылки. Лицензия прямо требует уведомления и передачу обязательств последующим получателям; отдельного требования прикладывать именно PDF в статье 6 нет. Копия PDF включена для удобства получения полного текста условий.

Проверенная копия лицензии скачана с официального адреса 30 ноября 2026:

- Файл: `data/licenses/License-COPDEM-30.pdf`.
- Размер: 113 786 байт; PDF, 3 страницы.
- SHA-256: `9cd37d37ea654bbcaf0a2e059e6a3a5b5f76072824d8dd860ccf274ada8951bd`.
- Оригинал: https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf

Дата доступа, полные download URL, byte counts, HTTP metadata и SHA-256 сохраняются в `raw/.../downloads.json`. Проверенные SHA-256 исходного пилота уже закреплены в `configs/data.yaml`.

## Фактические свойства пилота

| Source ID | Область | Native shape (H×W) | Размер загрузки, bytes | Split |
|---|---|---:|---:|---|
| lofoten_68_13 | часть Лофотен, N68 E013 | 3600×1800 | 3 446 596 | train |
| faroe_62_m7 | часть Фарер, N62 W007 | 3600×1800 | 3 003 533 | val |
| skye_57_m7 | запад Skye / Гебриды, N57 W007 | 3600×2400 | 10 184 295 | test |

GeoTIFF: float32, горизонтальная CRS EPSG:4326, высоты в метрах EGM2008. В этих трёх файлах nodata не задан, нули — действительные измеренные/отредактированные значения поверхности. Их нельзя автоматически заменять пропусками.

Между широтными поясами меняется число столбцов и шаг долготы. Реальные bounds читаются из геотегов: они не равны точно целым градусам из имени. AWS-версия удаляет общие крайние строки/столбцы исходных тайлов; требуется учитывать pixel-centre геометрию.

## Что из этих данных нельзя получить напрямую

1. Bare-earth DTM под лесом: это DSM.
2. Глубину озёр или морское дно: водная поверхность выровнена при создании продукта.
3. Надёжную маску всех водоёмов из `height <= 0`: высокогорные озёра выше нуля, а некоторые значения суши/артефактов ниже нуля.
4. Метровую детализацию из интерполяции сетки 30 м.
5. Пары «перспективная фотография → точная heightmap»: исходных RGB и камер в этом источнике нет.

## Следующий источник для мелкого игрового масштаба

**Kartverket DTM 1 м (Норвегия)** — кандидат для следующей версии датасета:

- https://kartverket.no/api-og-data/terrengdata
- https://kartverket.no/api-og-data/vilkar-for-bruk
- https://hoydedata.no/LaserInnsyn2/
- Service metadata: https://hoydedata.no/arcgis/rest/services/NHM_DTM_25833/ImageServer?f=pjson

При проверке service metadata действительно вернулись `pixelType=F32`, `bandCount=1`, `pixelSizeX=1`, `pixelSizeY=1`, `esriImageServiceDataTypeElevation`, EPSG:25833. Это проверка доступности сервиса, **не выполненная загрузка/проверка DTM-патчей**. Для включения в pipeline нужен отдельный адаптер native CRS и проверка условий конкретных исходных проектов. RGB hillshade из WMS не использовать вместо числовой высоты.

Общие открытые продукты Kartverket публикуются под CC BY 4.0; права отдельных сторонних проектов нужно проверять по их metadata. В текущий Copernicus-пилот DTM не подмешивается.
