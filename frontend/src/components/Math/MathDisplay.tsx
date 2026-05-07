import { MathJax } from 'better-react-mathjax'

interface MathDisplayProps {
  latex: string
}

export default function MathDisplay({ latex }: MathDisplayProps) {
  return (
    <MathJax dynamic>
      {`$$${latex}$$`}
    </MathJax>
  )
}
