# 公开实测数据获取清单

2026-12-07 第 1 轮从本机 Windows 核验入口。方案确认后，第 2 轮已将 HE-Arc 存档的 4 个 MATLAB 文件及说明、全部 13 个 CALCE 官方 ZIP 与解包文件入库。下载来源、SHA-256 对照、ZIP CRC 与磁盘路径见 [NASA 核验清单](nasa-ingest.json) 和 [CALCE 核验清单](calce-ingest.json)。下文保留下载路径与最初的可达性证据。

## NASA PCoE

| 来源 | 本机结果 | 用途 |
| --- | --- | --- |
| [NASA PCoE 官方目录](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) | HTTP 200 | 在第 5 项 **Batteries** 找到数据包与引用 |
| [官方目录所列 ZIP](https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip) | HEAD 和小范围 GET 均返回 S3 HTTP 403 `AccessDenied` | 官方首选。当前错误原因无法仅凭响应归因 |
| [PHM Society 镜像目录](https://data.phmsociety.org/nasa/) | 第 5 项指向同一 S3 对象 | 可查出处，下载入口相同 |
| [NASA Open Data 元数据](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) | 可查数据描述和字段，页面无附件 | 核对实测记录和引用线索 |
| [HE-Arc / HES-SO 高校存档，固定提交](https://labinfo.ing.he-arc.ch/gitlab/ticc/16TICc19/nasa-battery-dataset/-/tree/825edec5d0a879ae7cc723525f6e671c5718b0c5/data/BatteryAgingARC-FY08Q4) | 4 个 `.mat` 直链均返回 HTTP 200，读取到 `MATLAB 5.0 MAT-file` 文件头和对应文件大小。随附 `README.txt` 可读取 | 当前可访问的第三方备选，NASA 官方原包比对待完成 |

**手动获取。** 在 NASA 官方目录点开 **Batteries** 的压缩包。若官方链接可用，将原包存入 `data/raw/nasa_pcoe/archives/`，从 `5. Battery Data Set/1. BatteryAgingARC-FY08Q4.zip` 解出下表文件。当前 403 持续时，可经确认采用固定提交的高校存档，从每个文件页面使用下载按钮，或打开下表直链。目标目录为 `data/raw/nasa_pcoe/extracted/fy08q4/`。 [官方嵌套包路径的公开记录](https://aws.amazon.com/blogs/industries/empowering-ml-teams-with-amazon-q-automotive-knowledge/)

| 文件 | 高校存档报告字节数 | 直链 |
| --- | ---: | --- |
| `B0005.mat` | 15,956,874 | [下载 B0005.mat](https://labinfo.ing.he-arc.ch/gitlab/ticc/16TICc19/nasa-battery-dataset/-/raw/825edec5d0a879ae7cc723525f6e671c5718b0c5/data/BatteryAgingARC-FY08Q4/B0005.mat) |
| `B0006.mat` | 16,028,159 | [下载 B0006.mat](https://labinfo.ing.he-arc.ch/gitlab/ticc/16TICc19/nasa-battery-dataset/-/raw/825edec5d0a879ae7cc723525f6e671c5718b0c5/data/BatteryAgingARC-FY08Q4/B0006.mat) |
| `B0007.mat` | 16,049,460 | [下载 B0007.mat](https://labinfo.ing.he-arc.ch/gitlab/ticc/16TICc19/nasa-battery-dataset/-/raw/825edec5d0a879ae7cc723525f6e671c5718b0c5/data/BatteryAgingARC-FY08Q4/B0007.mat) |
| `B0018.mat` | 8,502,218 | [下载 B0018.mat](https://labinfo.ing.he-arc.ch/gitlab/ticc/16TICc19/nasa-battery-dataset/-/raw/825edec5d0a879ae7cc723525f6e671c5718b0c5/data/BatteryAgingARC-FY08Q4/B0018.mat) |
| `README.txt` | 2,834 | [查看随附说明](https://labinfo.ing.he-arc.ch/gitlab/ticc/16TICc19/nasa-battery-dataset/-/raw/825edec5d0a879ae7cc723525f6e671c5718b0c5/data/BatteryAgingARC-FY08Q4/README.txt) |

下列 SHA-256 取自 HE-Arc GitLab 文件元数据，并与 USTC 研究仓库的 Git LFS OID 逐项一致。入库时用本地文件重新计算并核对。这组值覆盖两个学术存档的元数据，NASA 官方原包的哈希仍待补验。 [HE-Arc 文件元数据示例](https://labinfo.ing.he-arc.ch/gitlab/api/v4/projects/ticc%2F16TICc19%2Fnasa-battery-dataset/repository/files/data%2FBatteryAgingARC-FY08Q4%2FB0005.mat?ref=825edec5d0a879ae7cc723525f6e671c5718b0c5) · [USTC 研究仓库](https://github.com/USTC-AI4EEE/RUL-Mamba/tree/main/Data/NASA_Data)

| 文件 | 两个学术存档一致的 SHA-256 |
| --- | --- |
| `B0005.mat` | `0eae4585baf3f200c09fe24c5ab884f1889679fc75206ca1aa19da704104f0b0` |
| `B0006.mat` | `fa818ab4db5db8ab21e910b6dd6c3e20d3761bb9672089e1a4de8f96074616c5` |
| `B0007.mat` | `d022afa086efaf54ab5b63f05220f5be178c8027e2fa8d68589db0e85a441a3b` |
| `B0018.mat` | `d1e6c923a43ea1c9666b3a90bbb521757a067fd60b4d17dbfaa49c50b179da69` |

MATLAB 文件按电芯保存充电、放电、阻抗等 `cycle` 记录。随附说明将四只电芯归为室温试验，放电电流均为 2 A，按上述电芯顺序的截止电压分别为 2.7、2.5、2.2、2.5 V。首批可用于检查不同截止电压下的数据处理，跨温度方案需要另选有明确温度协议的电芯。论文引用 B. Saha 和 K. Goebel（2007），*Battery Data Set*，NASA Ames Prognostics Data Repository，并记录实际获取源与版本。 [NASA 官方字段说明](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) · [FY08Q4 随附说明](https://labinfo.ing.he-arc.ch/gitlab/ticc/16TICc19/nasa-battery-dataset/-/raw/825edec5d0a879ae7cc723525f6e671c5718b0c5/data/BatteryAgingARC-FY08Q4/README.txt)

## CALCE 马里兰大学 CS2 / CX2

本机访问官方目录返回 HTTP 200。官方页面按电芯提供 ZIP。对列出的全部 27 个 ZIP 请求末尾 64 KiB，均返回 HTTP 206，并读到 ZIP 中央目录。该检查验证直链与压缩包目录可读，完整下载与归档内容校验待入库执行。 [CS2 官方下载项](https://calce.umd.edu/battery-data#CS2) · [CX2 官方下载项](https://calce.umd.edu/battery-data#CX2)

| 系列 | 建议第一批完整 ZIP | 当前官网全部编号（文件名为 `系列_编号.zip`） | 存放位置 |
| --- | --- | --- | --- |
| CS2 | `CS2_33.zip` 至 `CS2_38.zip`，共 6 个 | 3、5、6、7、8、9、21、24、25、33、34、35、36、37、38 | `data/raw/calce/cs2/archives/`。解包进入同系列 `extracted/CS2_编号/` |
| CX2 | `CX2_16.zip` 和 `CX2_33.zip` 至 `CX2_38.zip`，共 7 个 | 3、4、8、16、31、32、33、34、35、36、37、38 | `data/raw/calce/cx2/archives/`。解包进入同系列 `extracted/CX2_编号/` |

手动下载从官网点击对应电芯。脚本可用 `curl.exe --fail --location` 访问与官网一致的逐电芯地址。下面一行可在项目根目录复查代表性链接，发送字节范围请求并丢弃响应体。

```powershell
curl.exe -fLsS -D - --range 0-3 --max-filesize 4 --max-time 15 -o NUL 'https://web.calce.umd.edu/batteries/data/CS2_35.zip'
```

实际 ZIP 目录中，文件以 `.xlsx` 为主，另有部分 `.xls`、`.txt` 与 `.csv`。例如 `CX2_16.zip` 同时含 `.xlsx` 与 `.txt`，`CX2_4.zip` 索引里有 `.txt` 与 `.csv`。入库时保留原命名和层级。CS2_33/34 与 CS2_35–38 可作为不同名义放电倍率的首批候选。对 CX2_34/36/37/38，当前与旧版官网分别写 0.5C 和 1C，应利用工作簿中的实际放电电流及 1.35 Ah 标称容量核对倍率后再定义工况。论文引用 CALCE 数据入口及所用实验对应的论文。 [CALCE 当前目录](https://calce.umd.edu/battery-data) · [CALCE 官方旧档](https://web.calce.umd.edu/batteries/data/)

入库时分别核对每个 ZIP 可正常解包、每个 NASA `.mat` 与电芯编号对应，再记录下载来源、日期、字节数和 `Get-FileHash -Algorithm SHA256` 的结果。第一次核验应先确认电芯 ID、容量单位、报表列、放电截止和寿命终点可比性。
