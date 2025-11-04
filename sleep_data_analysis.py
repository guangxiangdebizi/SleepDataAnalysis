#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
睡眠数据分析脚本
分析枕头传感器数据和手环数据，评估睡眠质量
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("="*80)
print("睡眠数据分析系统")
print("="*80)

# ==================== 1. 数据读取 ====================
print("\n【步骤1】读取数据...")

try:
    pillow_df = pd.read_csv('pillow_audio_movement_data(1).csv')
    wristband_df = pd.read_csv('wristband_data(1).csv')
    print("[OK] 数据读取成功！")
except Exception as e:
    print(f"[ERROR] 数据读取失败：{e}")
    exit(1)

# ==================== 2. 数据概述 ====================
print("\n" + "="*80)
print("【步骤2】数据概述")
print("="*80)

print("\n[数据] 枕头传感器数据概况：")
print(f"   - 数据量：{len(pillow_df):,} 条记录")
print(f"   - 时间跨度：{pillow_df['local_timestamp'].iloc[0]} → {pillow_df['local_timestamp'].iloc[-1]}")
print(f"   - 字段数：{len(pillow_df.columns)} 个")
print(f"   - 主要指标：音频（左右声道）、加速度、陀螺仪、运动检测")

print("\n[数据] 手环数据概况：")
print(f"   - 数据量：{len(wristband_df):,} 条记录")
print(f"   - 时间跨度：{wristband_df['local_timestamp'].iloc[0]} → {wristband_df['local_timestamp'].iloc[-1]}")
print(f"   - 字段数：{len(wristband_df.columns)} 个")
print(f"   - 主要指标：心率、血氧、HRV（RMSSD/SDNN）、运动检测")

print("\n" + "-"*80)
print("枕头数据前5行样本：")
print(pillow_df.head())

print("\n" + "-"*80)
print("手环数据前5行样本：")
print(wristband_df.head())

print("\n" + "-"*80)
print("枕头数据统计摘要：")
print(pillow_df.describe())

print("\n" + "-"*80)
print("手环数据统计摘要：")
print(wristband_df.describe())

# ==================== 3. 数据预处理 ====================
print("\n" + "="*80)
print("【步骤3】数据预处理...")
print("="*80)

# 转换时间戳
pillow_df['timestamp'] = pd.to_datetime(pillow_df['local_timestamp'])
wristband_df['timestamp'] = pd.to_datetime(wristband_df['local_timestamp'])

# 计算睡眠时长
sleep_start = pillow_df['timestamp'].min()
sleep_end = pillow_df['timestamp'].max()
sleep_duration = (sleep_end - sleep_start).total_seconds() / 3600

print(f"[OK] 睡眠起始时间：{sleep_start}")
print(f"[OK] 睡眠结束时间：{sleep_end}")
print(f"[OK] 总睡眠时长：{sleep_duration:.2f} 小时")

# ==================== 4. 深度数据分析 ====================
print("\n" + "="*80)
print("【步骤4】深度数据分析")
print("="*80)

# 4.1 运动分析
print("\n[运动] 运动与翻身分析：")
pillow_movement = pillow_df['movement_detected'].sum()
pillow_movement_pct = (pillow_movement / len(pillow_df)) * 100
wristband_movement = wristband_df['movement_detected'].sum()
wristband_flip = wristband_df['flip_count'].max()

print(f"   - 枕头检测到运动：{pillow_movement} 次 ({pillow_movement_pct:.2f}%)")
print(f"   - 手环检测到运动：{wristband_movement} 次")
print(f"   - 翻身次数：{wristband_flip} 次")
print(f"   - 每小时翻身：{wristband_flip/sleep_duration:.1f} 次/小时")

if wristband_flip/sleep_duration > 15:
    print("   [!] 翻身频繁，睡眠可能较浅或不安稳")
elif wristband_flip/sleep_duration < 5:
    print("   [OK] 翻身适中，睡眠较为稳定")

# 4.2 心率分析
print("\n[心率] 心率分析：")
hr_mean = wristband_df['heart_rate'].mean()
hr_min = wristband_df['heart_rate'].min()
hr_max = wristband_df['heart_rate'].max()
hr_std = wristband_df['heart_rate'].std()

print(f"   - 平均心率：{hr_mean:.1f} bpm")
print(f"   - 心率范围：{hr_min} - {hr_max} bpm")
print(f"   - 心率标准差：{hr_std:.2f}")

if hr_mean < 60:
    print("   [OK] 睡眠心率偏低，处于良好的休息状态")
elif hr_mean > 80:
    print("   [!] 睡眠心率偏高，可能压力较大或睡眠质量欠佳")
else:
    print("   [OK] 睡眠心率正常范围")

# 4.3 血氧分析
print("\n[血氧] 血氧饱和度分析：")
spo2_mean = wristband_df['blood_oxygen'].mean()
spo2_min = wristband_df['blood_oxygen'].min()
spo2_below_95 = (wristband_df['blood_oxygen'] < 95).sum()
spo2_below_95_pct = (spo2_below_95 / len(wristband_df)) * 100

print(f"   - 平均血氧：{spo2_mean:.1f}%")
print(f"   - 最低血氧：{spo2_min}%")
print(f"   - 低血氧时间：{spo2_below_95} 次 ({spo2_below_95_pct:.2f}%)")

if spo2_min < 90:
    print("   [!] 出现严重低氧，建议就医检查是否有睡眠呼吸暂停")
elif spo2_below_95_pct > 10:
    print("   [!] 低氧时间较多，需关注呼吸道健康")
else:
    print("   [OK] 血氧水平正常")

# 4.4 心率变异性（HRV）分析
print("\n[HRV] 心率变异性（HRV）分析：")
rmssd_mean = wristband_df['rmssd'].mean()
sdnn_mean = wristband_df['sdnn'].mean()

print(f"   - 平均RMSSD：{rmssd_mean:.1f} ms")
print(f"   - 平均SDNN：{sdnn_mean:.1f} ms")

if rmssd_mean > 20:
    print("   [OK] HRV较高，自主神经系统恢复良好")
elif rmssd_mean < 15:
    print("   [!] HRV偏低，可能疲劳或压力较大")
else:
    print("   [OK] HRV正常")

# 4.5 音频分析（可能的打鼾检测）
print("\n[音频] 音频活动分析：")
left_audio_mean = pillow_df['left_audio_avg'].mean()
right_audio_mean = pillow_df['right_audio_avg'].mean()
audio_threshold = 5000  # 高音频阈值

high_audio_events = ((pillow_df['left_audio_avg'] > audio_threshold) | 
                     (pillow_df['right_audio_avg'] > audio_threshold)).sum()
high_audio_pct = (high_audio_events / len(pillow_df)) * 100

print(f"   - 左声道平均：{left_audio_mean:.1f}")
print(f"   - 右声道平均：{right_audio_mean:.1f}")
print(f"   - 高音频事件：{high_audio_events} 次 ({high_audio_pct:.2f}%)")

if high_audio_pct > 5:
    print("   [!] 检测到较多高音频活动，可能存在打鼾")
elif high_audio_pct > 1:
    print("   [i] 存在轻微音频活动")
else:
    print("   [OK] 睡眠环境安静")

# ==================== 5. 睡眠质量评分 ====================
print("\n" + "="*80)
print("【步骤5】睡眠质量综合评分")
print("="*80)

score = 100

# 运动评分
if wristband_flip/sleep_duration > 15:
    score -= 15
    print("[X] 运动评分：-15分（翻身频繁）")
elif wristband_flip/sleep_duration < 5:
    print("[OK] 运动评分：满分（翻身适中）")
else:
    score -= 5
    print("[!] 运动评分：-5分（翻身略多）")

# 心率评分
if hr_mean > 80:
    score -= 15
    print("[X] 心率评分：-15分（心率偏高）")
elif hr_mean < 60:
    print("[OK] 心率评分：满分（心率理想）")
else:
    score -= 5
    print("[!] 心率评分：-5分（心率略高）")

# 血氧评分
if spo2_min < 90:
    score -= 20
    print("[X] 血氧评分：-20分（严重低氧）")
elif spo2_below_95_pct > 10:
    score -= 10
    print("[X] 血氧评分：-10分（低氧时间较多）")
else:
    print("[OK] 血氧评分：满分")

# HRV评分
if rmssd_mean < 15:
    score -= 10
    print("[X] HRV评分：-10分（恢复不佳）")
else:
    print("[OK] HRV评分：满分")

# 音频评分
if high_audio_pct > 5:
    score -= 15
    print("[X] 音频评分：-15分（打鼾明显）")
elif high_audio_pct > 1:
    score -= 5
    print("[!] 音频评分：-5分（轻微打鼾）")
else:
    print("[OK] 音频评分：满分")

print("\n" + "="*80)
print(f"【最终睡眠质量评分】：{score}/100分")
if score >= 90:
    print("[★] 评级：优秀 - 睡眠质量非常好！")
elif score >= 75:
    print("[+] 评级：良好 - 睡眠质量不错，可以继续保持")
elif score >= 60:
    print("[=] 评级：一般 - 睡眠质量尚可，有改善空间")
else:
    print("[-] 评级：较差 - 睡眠质量欠佳，建议改善睡眠习惯或就医")
print("="*80)

# ==================== 6. 生成可视化报告 ====================
print("\n【步骤6】生成可视化图表...")

fig = plt.figure(figsize=(16, 12))

# 6.1 心率趋势
ax1 = plt.subplot(3, 3, 1)
wristband_df.plot(x='timestamp', y='heart_rate', ax=ax1, color='red', alpha=0.7)
ax1.axhline(y=hr_mean, color='blue', linestyle='--', label=f'平均: {hr_mean:.1f}')
ax1.set_title('心率变化趋势', fontsize=12, fontweight='bold')
ax1.set_xlabel('时间')
ax1.set_ylabel('心率 (bpm)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 6.2 血氧趋势
ax2 = plt.subplot(3, 3, 2)
wristband_df.plot(x='timestamp', y='blood_oxygen', ax=ax2, color='blue', alpha=0.7)
ax2.axhline(y=95, color='red', linestyle='--', label='警戒线: 95%')
ax2.set_title('血氧饱和度趋势', fontsize=12, fontweight='bold')
ax2.set_xlabel('时间')
ax2.set_ylabel('血氧 (%)')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 6.3 HRV趋势
ax3 = plt.subplot(3, 3, 3)
wristband_df.plot(x='timestamp', y='rmssd', ax=ax3, color='green', alpha=0.7, label='RMSSD')
wristband_df.plot(x='timestamp', y='sdnn', ax=ax3, color='orange', alpha=0.7, label='SDNN')
ax3.set_title('心率变异性（HRV）', fontsize=12, fontweight='bold')
ax3.set_xlabel('时间')
ax3.set_ylabel('HRV (ms)')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 6.4 音频活动
ax4 = plt.subplot(3, 3, 4)
pillow_df_sample = pillow_df[::10]  # 采样以提高速度
ax4.plot(pillow_df_sample['timestamp'], pillow_df_sample['left_audio_avg'], 
         alpha=0.6, label='左声道', color='purple')
ax4.plot(pillow_df_sample['timestamp'], pillow_df_sample['right_audio_avg'], 
         alpha=0.6, label='右声道', color='pink')
ax4.axhline(y=audio_threshold, color='red', linestyle='--', label='高音频阈值')
ax4.set_title('音频活动（可能的打鼾）', fontsize=12, fontweight='bold')
ax4.set_xlabel('时间')
ax4.set_ylabel('音频强度')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 6.5 运动检测
ax5 = plt.subplot(3, 3, 5)
pillow_movement_series = pillow_df.groupby(pillow_df['timestamp'].dt.floor('5min'))['movement_detected'].sum()
pillow_movement_series.plot(kind='bar', ax=ax5, color='brown', alpha=0.7)
ax5.set_title('运动活动分布（每5分钟）', fontsize=12, fontweight='bold')
ax5.set_xlabel('时间段')
ax5.set_ylabel('运动次数')
ax5.tick_params(axis='x', rotation=45, labelsize=7)
ax5.grid(True, alpha=0.3)

# 6.6 心率分布
ax6 = plt.subplot(3, 3, 6)
wristband_df['heart_rate'].hist(bins=30, ax=ax6, color='crimson', alpha=0.7, edgecolor='black')
ax6.axvline(x=hr_mean, color='blue', linestyle='--', linewidth=2, label=f'平均: {hr_mean:.1f}')
ax6.set_title('心率分布', fontsize=12, fontweight='bold')
ax6.set_xlabel('心率 (bpm)')
ax6.set_ylabel('频次')
ax6.legend()
ax6.grid(True, alpha=0.3)

# 6.7 血氧分布
ax7 = plt.subplot(3, 3, 7)
wristband_df['blood_oxygen'].hist(bins=20, ax=ax7, color='dodgerblue', alpha=0.7, edgecolor='black')
ax7.axvline(x=spo2_mean, color='red', linestyle='--', linewidth=2, label=f'平均: {spo2_mean:.1f}%')
ax7.set_title('血氧分布', fontsize=12, fontweight='bold')
ax7.set_xlabel('血氧 (%)')
ax7.set_ylabel('频次')
ax7.legend()
ax7.grid(True, alpha=0.3)

# 6.8 睡眠质量评分雷达图
ax8 = plt.subplot(3, 3, 8, projection='polar')
categories = ['心率', '血氧', 'HRV', '运动', '音频']
values = [
    100 if hr_mean < 60 else (85 if hr_mean < 80 else 70),
    100 if spo2_min >= 95 else 80,
    100 if rmssd_mean > 20 else (85 if rmssd_mean > 15 else 70),
    100 if wristband_flip/sleep_duration < 5 else (85 if wristband_flip/sleep_duration < 15 else 70),
    100 if high_audio_pct < 1 else (85 if high_audio_pct < 5 else 70)
]
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
values += values[:1]
angles += angles[:1]

ax8.plot(angles, values, 'o-', linewidth=2, color='green', alpha=0.7)
ax8.fill(angles, values, alpha=0.25, color='green')
ax8.set_xticks(angles[:-1])
ax8.set_xticklabels(categories)
ax8.set_ylim(0, 100)
ax8.set_title('睡眠质量多维评估', fontsize=12, fontweight='bold', pad=20)
ax8.grid(True)

# 6.9 综合评分
ax9 = plt.subplot(3, 3, 9)
ax9.text(0.5, 0.6, f'{score}', fontsize=80, ha='center', va='center', 
         color='green' if score >= 75 else ('orange' if score >= 60 else 'red'),
         fontweight='bold')
ax9.text(0.5, 0.3, '睡眠质量评分', fontsize=16, ha='center', va='center')
if score >= 90:
    rating = '优秀 🌟'
elif score >= 75:
    rating = '良好 😊'
elif score >= 60:
    rating = '一般 😐'
else:
    rating = '较差 😰'
ax9.text(0.5, 0.15, rating, fontsize=14, ha='center', va='center')
ax9.axis('off')

plt.suptitle('睡眠质量分析报告', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('sleep_analysis_report.png', dpi=300, bbox_inches='tight')
print("[OK] 可视化图表已保存：sleep_analysis_report.png")

# ==================== 7. 生成文字报告 ====================
print("\n【步骤7】生成分析报告...")

report = f"""
{'='*80}
                           睡眠质量分析报告
{'='*80}

[日期] 睡眠日期：{sleep_start.date()}
[时间] 睡眠时段：{sleep_start.strftime('%H:%M')} - {sleep_end.strftime('%H:%M')}
[时长] 睡眠时长：{sleep_duration:.2f} 小时

{'='*80}
                           核心指标
{'='*80}

[心率] 心率指标：
   - 平均心率：{hr_mean:.1f} bpm
   - 心率范围：{hr_min} - {hr_max} bpm
   - 心率稳定性：标准差 {hr_std:.2f}

[血氧] 血氧指标：
   - 平均血氧：{spo2_mean:.1f}%
   - 最低血氧：{spo2_min}%
   - 低氧时长：{spo2_below_95_pct:.2f}% 的睡眠时间

[HRV] 心率变异性（HRV）：
   - RMSSD：{rmssd_mean:.1f} ms
   - SDNN：{sdnn_mean:.1f} ms

[运动] 运动指标：
   - 翻身次数：{wristband_flip} 次
   - 每小时翻身：{wristband_flip/sleep_duration:.1f} 次
   - 运动时长：{pillow_movement_pct:.2f}% 的睡眠时间

[音频] 音频指标：
   - 高音频活动：{high_audio_pct:.2f}% 的睡眠时间
   - 左声道均值：{left_audio_mean:.1f}
   - 右声道均值：{right_audio_mean:.1f}

{'='*80}
                           睡眠质量评分
{'='*80}

[评分] 综合得分：{score}/100分

"""

if score >= 90:
    report += "[★★★★★] 评级：优秀\n"
    report += "您的睡眠质量非常好！各项指标都很健康，请继续保持良好的睡眠习惯。\n"
elif score >= 75:
    report += "[★★★★☆] 评级：良好\n"
    report += "您的睡眠质量不错，大部分指标正常，可以继续保持当前的睡眠规律。\n"
elif score >= 60:
    report += "[★★★☆☆] 评级：一般\n"
    report += "您的睡眠质量尚可，但仍有改善空间，建议注意改善睡眠环境和习惯。\n"
else:
    report += "[★★☆☆☆] 评级：较差\n"
    report += "您的睡眠质量欠佳，建议重视睡眠问题，改善睡眠习惯或寻求专业医疗帮助。\n"

report += f"\n{'='*80}\n"
report += "                           改善建议\n"
report += f"{'='*80}\n\n"

suggestions = []
if wristband_flip/sleep_duration > 15:
    suggestions.append("- 翻身频繁：睡前避免摄入咖啡因，保持卧室适宜温度（18-22°C）")
if hr_mean > 80:
    suggestions.append("- 心率偏高：睡前进行放松活动（冥想、深呼吸），避免激烈运动")
if spo2_below_95_pct > 10:
    suggestions.append("- 血氧偏低：检查是否有睡眠呼吸暂停，建议就医检查")
if rmssd_mean < 15:
    suggestions.append("- HRV偏低：注意减压，保证充足睡眠时间，适当运动")
if high_audio_pct > 5:
    suggestions.append("- 打鼾明显：侧卧睡姿，控制体重，必要时使用止鼾器或就医")

if not suggestions:
    report += "[OK] 您的睡眠各项指标均良好，请继续保持！\n"
else:
    for suggestion in suggestions:
        report += f"{suggestion}\n"

report += f"\n{'='*80}\n"
report += "报告生成时间：" + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + "\n"
report += f"{'='*80}\n"

print(report)

# 保存报告
with open('sleep_analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print("[OK] 文字报告已保存：sleep_analysis_report.txt")

print("\n" + "="*80)
print("分析完成！")
print("="*80)
print("\n生成的文件：")
print("  1. sleep_analysis_report.png  - 可视化图表")
print("  2. sleep_analysis_report.txt  - 文字分析报告")
print("\n" + "="*80)

