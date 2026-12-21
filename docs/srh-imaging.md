# SRH 原始观测下载与单帧微波成像

**用途与读者。** 本指南面向已有或准备获取 SRH 原始 FITS 的使用者，介绍如何选取圆偏振扫描、调用台站成像后端并检查图像。图像的绝对亮温和通量定标需要独立验证。

## 输入与符号

| 名称 | 约定 |
| --- | --- |
| SRH0306、SRH0612、SRH1224 | 档案中的三个相应子阵 |
| 原始 FITS | 指定子阵的干涉观测，使用命名扩展 `SRH_DATA` |
| 复可见度 | 天线对记录的干涉信号，含幅度和相位 |
| `time_lcp`、`time_rcp` | 两路圆偏振各自相对于 `DATE-OBS` 的 UTC 日界秒数 |
| `frequency` | 原始频率列，按 FITS 列单位转换为 MHz |
| `corrplot` | 台站日产品，用于查看时序和挑选重建时段 |
| I、V、PSF | 总强度、圆偏振和点扩散函数 |

## 下载原始 FITS

在仓库根目录运行，替换 UTC 时间和子阵。先预览，再给出明确的下载目录。

```bash
./Apps/run.sh workflow radio srh-download \
  --start '<UTC-start>' --end '<UTC-end>' --band 0306 --dry-run

./Apps/run.sh workflow radio srh-download \
  --start '<UTC-start>' --end '<UTC-end>' --band 0306 \
  --output-dir Local/observations/srh
```

Windows 使用 `Apps/run.ps1` 加相同的参数。完整 UTC 时间采用 `YYYY-MM-DDThh:mm:ssZ`，跨午夜时写明次日日期。重复 `--band` 可选多个子阵。

台站域名无法解析时，可以用 `--archive-address` 传入已确认的台站公网 IP。计划与下载状态记录所用地址。[台站档案入口](https://radiomag.iszf.irk.ru/books/sibirskii-radiogeliograf/page/ssylki-na-resursy)

[实现] 下载计划使用台站匿名 FTP 目录中的文件名时刻，区间包含两端。预览输出 JSON 并报告无法访问的目录。显式启用 `--end-overlap-seconds` 时，每个子阵可加入容差内的第一个后续文件，并将该项标记为估计覆盖。扫描覆盖需读取原始 FITS 时钟。下载器在保存前校验字节数、FITS 结构、观测身份，以及存在时的 FITS 校验和。[下载模块](../Python/solar_toolkit/net/srh.py)

## 重建单帧

可见度在空间频率平面上采样。重建先求解天线增益，再由台站后端使用 CLEAN 生成微波图像。选择同一频率的代表扫描后，检查两路偏振的实际时刻。以用户给定的预期延迟和容差为配对条件。

```text
|(t_RCP - t_LCP) - expected_delay| <= pair_tolerance
```

[实现] 只对包数完整的扫描进行配对，每路原始扫描最多使用一次。跨索引配对将实际 RCP 记录复制到供后端读取的临时副本。I/V 图使用 FITS 太阳投影坐标，PSF 图使用相对角度。输出记录实际扫描索引与迟延。[扫描读取与配对](../Python/solar_toolkit/radio/srh.py) · [成像示例](../Python/examples/radio/srh_single_frame.py)

先按台站说明在单独管理的环境中准备可选后端。示例使用已安装的 `srh_synth` 和 `srhimages`，运行时无需安装任何软件。版本接口参考 `srh_synth` 0.7.10 和 `srhimages` 0.3.4。[台站成像说明](https://radiomag.iszf.irk.ru/books/sibirskii-radiogeliograf/page/sintez-radioizobrazenii-s-pomoshhiu-paketa-srh-synth)

```bash
MINIFORGE_CONDA="<miniforge-root>/bin/conda"
"$MINIFORGE_CONDA" run -n solarphysics_env_latest python \
  Python/examples/radio/srh_single_frame.py \
  --input '<raw-FITS>' --frequency-mhz '<MHz>' --scan-index '<index>' \
  --expected-rcp-delay-s '<seconds>' --pair-tolerance-s '<seconds>' \
  --output-dir Local/outputs/srh-single-frame
```

扫描索引从零开始，指 LCP 原始索引。只有已核对 FITS 单位卡与实际编码冲突时才用 `--frequency-unit` 明确覆盖。默认用目标扫描求增益。指定 `--calibration-input` 和 `--calibration-scans` 可使用同子阵、同频的独立扫描求增益，并将增益应用到目标单帧。背景增益校准和图像背景扣除是两个不同的操作。

## 检查结果

| 情形 | 检查 |
| --- | --- |
| 日产品或空窗口 | `corrplot` 与原始可见度是不同的产品。用下载计划区分空结果和不可用目录。 |
| 频率、包数或偏振配对异常 | 核对仪器和频率单位、实际时刻、完整包数及容差。示例需要有效配对才能重建。 |
| I/V 结构相似或有条纹 | 检查增益、偏振时间差、孔径覆盖和 PSF。快速变化及旁瓣都会限制可解释性。 |
| 结果缺少物理单位 | 检查后端 FITS 的 `BUNIT` 和独立定标依据。显示数值保留后端输出单位。 |

比对 `run_summary.json` 中的输入、匹配时刻和频率，并检查 I/V 的 `DATE-OBS`、`OBS-FREQ`、偏振标签和太阳投影坐标。检查图中的 PSF 用于识别响应主瓣与旁瓣。换用增益或重建设置时，保留各次运行的独立目录以便比较。

## 代码入口

- [SRH 下载计划与传输](../Python/solar_toolkit/net/srh.py)
- [SRH FITS 元数据与偏振扫描配对](../Python/solar_toolkit/radio/srh.py)
- [SRH 单帧示例](../Python/examples/radio/srh_single_frame.py)
- [Apps 命令](../Apps/src/solar_apps/workflows/radio/srh_download.py)
