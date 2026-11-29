import { motion } from 'framer-motion';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { getSeverityMeta } from '../constants/severity';
import type { ClassProbability } from '../types/prediction';

interface ProbabilityChartProps {
  probabilities: ClassProbability[];
  predictedClass: number;
}

interface ChartDatum {
  classId: number;
  label: string;
  percentage: number;
  formattedPct: string;
  description: string;
  isPredicted: boolean;
  fillColor: string;
}

export function ProbabilityChart({
  probabilities,
  predictedClass,
}: ProbabilityChartProps) {
  const chartData: ChartDatum[] = probabilities.map((item) => {
    const meta = getSeverityMeta(item.class_id);
    const pct = Number((item.probability * 100).toFixed(2));
    const isPredicted = item.class_id === predictedClass;
    return {
      classId: item.class_id,
      label: item.label,
      percentage: pct,
      formattedPct: `${pct.toFixed(2)}%`,
      description: item.description,
      isPredicted,
      fillColor: isPredicted ? meta.accentColor : '#C7D0C6',
    };
  });

  return (
    <motion.section
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, delay: 0.06, ease: [0.22, 1, 0.36, 1] }}
      className="rounded-2xl border border-[#DCE0D8] bg-[#FFFFFF] p-6 shadow-xs"
    >
      <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2 border-b border-[#ECEEE8] pb-4">
        <div>
          <p className="text-[11px] font-semibold tracking-wider text-[#244C43] uppercase">
            Softmax Output
          </p>
          <h3 className="font-heading mt-1 text-lg font-semibold text-[#252C28]">
            Class Probability Distribution
          </h3>
        </div>
        <span className="font-mono-tabular text-xs text-[#6B736D]">
          Sum = 100.00%
        </span>
      </div>

      {/* Horizontal Recharts Bar Chart */}
      <div className="h-[260px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 6, right: 60, left: 6, bottom: 6 }}
            barCategoryGap="24%"
          >
            <CartesianGrid
              horizontal={false}
              stroke="#ECEEE8"
              strokeDasharray="3 3"
            />
            <XAxis
              type="number"
              domain={[0, 100]}
              tickFormatter={(v: number) => `${v}%`}
              tick={{ fill: '#6B736D', fontSize: 11, fontFamily: 'JetBrains Mono' }}
              axisLine={{ stroke: '#E2E4DD' }}
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="label"
              width={94}
              tick={{ fill: '#303833', fontSize: 12, fontWeight: 500 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              cursor={{ fill: '#F3F2EC', opacity: 0.7 }}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const d = payload[0].payload as ChartDatum;
                return (
                  <div className="rounded-lg border border-[#D4DDD4] bg-[#FFFFFF] px-3.5 py-2.5 text-xs shadow-sm">
                    <p className="font-heading font-semibold text-[#252C28]">
                      Class {d.classId}: {d.label}
                    </p>
                    <p className="mt-0.5 text-[#616963]">{d.description}</p>
                    <p className="font-mono-tabular mt-1.5 font-semibold text-[#244C43]">
                      Probability: {d.formattedPct}
                    </p>
                  </div>
                );
              }}
            />
            <Bar dataKey="percentage" radius={[0, 6, 6, 0]} animationDuration={550}>
              {chartData.map((entry) => (
                <Cell key={entry.classId} fill={entry.fillColor} />
              ))}
              <LabelList
                dataKey="formattedPct"
                position="right"
                style={{
                  fill: '#303833',
                  fontSize: 11,
                  fontFamily: 'JetBrains Mono',
                  fontWeight: 500,
                }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Structured Numerical Reference List */}
      <div className="mt-5 divide-y divide-[#ECEEE8] border-t border-[#ECEEE8] pt-2">
        {chartData.map((item) => {
          const meta = getSeverityMeta(item.classId);
          return (
            <div
              key={item.classId}
              className={`flex items-center justify-between gap-4 rounded px-2 py-2.5 text-xs transition-colors hover:bg-[#FAFBF9] ${
                item.isPredicted ? 'font-semibold text-[#222925]' : 'text-[#5A625C]'
              }`}
            >
              <div className="flex items-center gap-2.5">
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{
                    backgroundColor: item.isPredicted ? meta.accentColor : '#CBD3CA',
                  }}
                />
                <span>
                  {item.classId} &middot; {item.label}
                </span>
                {item.isPredicted && (
                  <span
                    className="rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase"
                    style={{
                      backgroundColor: meta.softBg,
                      color: meta.badgeText,
                    }}
                  >
                    Predicted
                  </span>
                )}
              </div>
              <span className="font-mono-tabular">{item.formattedPct}</span>
            </div>
          );
        })}
      </div>
    </motion.section>
  );
}
