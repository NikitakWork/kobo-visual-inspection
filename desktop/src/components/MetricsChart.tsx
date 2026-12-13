import { useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { Line } from 'react-chartjs-2'
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Tooltip,
  Legend,
  Filler,
} from 'chart.js'

// Register only the components we need to keep the bundle small and tree-shakeable.
ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend, Filler)

interface MetricsChartProps {
  scores: number[]        // anomaly scores per inspection (most recent last)
  threshold: number
  labels?: string[]
}

export const MetricsChart = ({
  scores,
  threshold,
  labels,
}: MetricsChartProps): JSX.Element => {
  const { t, i18n } = useTranslation()

  const data = useMemo(() => {
    const dataLabels = labels ?? scores.map((_, i) => `#${i + 1}`)
    return {
      labels: dataLabels,
      datasets: [
        {
          label: t('metrics.score', { defaultValue: 'Anomaly score' }),
          data: scores,
          borderColor: '#ff6b00',
          backgroundColor: 'rgba(255, 107, 0, 0.12)',
          pointBackgroundColor: '#ff6b00',
          pointBorderColor: '#0a0a0a',
          pointBorderWidth: 2,
          pointRadius: 4,
          fill: true,
          tension: 0.3,
          borderWidth: 2,
        },
        {
          label: t('dashboard.threshold', { defaultValue: 'Threshold' }),
          data: scores.map(() => threshold),
          borderColor: '#949494',
          borderDash: [6, 4],
          borderWidth: 1.5,
          pointRadius: 0,
          fill: false,
          tension: 0,
        },
      ],
    }
  }, [scores, threshold, labels, t, i18n.language])

  const options = useMemo(() => ({
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: 'nearest' as const, intersect: false },
    plugins: {
      legend: {
        display: true,
        position: 'top' as const,
        labels: { color: '#64748b', font: { family: 'monospace', size: 10 }, boxWidth: 10 },
      },
      tooltip: {
        mode: 'nearest' as const,
        intersect: false,
        backgroundColor: 'rgba(15, 23, 42, 0.92)',
        titleColor: '#f8fafc',
        titleFont: { family: 'monospace', size: 11 },
        bodyColor: '#f8fafc',
        bodyFont: { family: 'monospace', size: 11 },
        borderColor: '#334155',
        borderWidth: 1,
        padding: 8,
        displayColors: false,
        callbacks: {
          label: (ctx: any) => `${t('metrics.score', { defaultValue: 'Score' })}: ${Number(ctx.parsed.y ?? 0).toFixed(2)}`,
        },
      },
    },
    scales: {
      x: {
        ticks: { color: '#64748b', font: { family: 'monospace', size: 9 } },
        grid: { color: '#e2e8f0', drawBorder: false },
      },
      y: {
        ticks: { color: '#64748b', font: { family: 'monospace', size: 9 } },
        grid: { color: '#e2e8f0', drawBorder: false },
        beginAtZero: true,
        suggestedMin: 0,
      },
    },
  }), [t, i18n.language])

  return (
    <div className="panel panel-body">
      <div className="mb-3">
        <h3 className="text-xs font-mono text-industrial-ink tracking-wider uppercase mb-2">
          {t('metrics.chart', { defaultValue: 'Anomaly Score History' })}
        </h3>
        {scores.length === 0 && (
          <p className="text-[10px] text-industrial-ink-muted font-mono">
            {t('metrics.no_data', { defaultValue: 'No inspection data yet' })}
          </p>
        )}
      </div>
      <div style={{ height: 220 }}>
        <Line
          data={data}
          options={options}
          plugins={[]}
          height={220}
          width={600}
        />
      </div>
    </div>
  )
}
